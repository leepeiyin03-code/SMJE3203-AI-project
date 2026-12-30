"""Small NumPy temporal CNN. --check uses toy data; --train starts CNC training.

Inputs are the original ordered readings from existing 10-reading windows,
not the 36 statistics. Validation only; this script never opens the test split.
"""

import argparse
import copy
import csv
import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from cnn_core import ROOT, Adam, StandardScaler, binary_log_loss, read_rows, sigmoid


# EDIT HERE. Start small; change inputs BETWEEN runs, never during a run.
SETTINGS = {
    'signal_group': 'all_9',
    'dataset': 'cleaned_10',
    'custom_signals': None,         # Or a list of allowed signal names below
    'filters': 4,                  # Number of learned temporal patterns
    'kernel_size': 3,              # Consecutive readings examined by a filter
    'learning_rate': 0.003,
    'batch_size': 64,              # Windows per weight update
    'alpha': 0.1,                  # L2: alpha/(2*n_training_windows), weights only
    'activation': 'leaky_relu',
    'negative_slope': 0.01,
    'max_epochs': 300,
    'patience': 30,
    'min_delta': 0.0001,
    'seeds': [7, 21, 42],
    'threshold': 0.50,
    'output': 'Results/leaky_relu_cnn/validation_runs',
}

# These nested groups are defined before looking at scores, not selected by labels.
SIGNAL_GROUPS = {
    'spindle_1': ['S1_CurrentFeedback'],
    'spindle_2': ['S1_CurrentFeedback', 'S1_OutputPower'],
    'spindle_3': ['S1_CurrentFeedback', 'S1_OutputPower', 'S1_OutputCurrent'],
    'all_9': ['S1_CurrentFeedback', 'S1_OutputPower', 'S1_OutputCurrent',
              'X1_CurrentFeedback', 'X1_OutputPower', 'X1_OutputCurrent',
              'Y1_CurrentFeedback', 'Y1_OutputPower', 'Y1_OutputCurrent'],
}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_settings(settings):
    for key in ('filters', 'kernel_size', 'batch_size', 'max_epochs', 'patience'):
        if not isinstance(settings[key], int) or isinstance(settings[key], bool) or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if settings['kernel_size'] > 20:
        raise ValueError('kernel_size cannot exceed the 20-reading window')
    for key in ('learning_rate', 'alpha', 'min_delta', 'threshold'):
        if not np.isfinite(settings[key]):
            raise ValueError(f'{key} must be finite')
    if settings['learning_rate'] <= 0 or settings['alpha'] < 0 or settings['min_delta'] < 0:
        raise ValueError('Use learning_rate > 0, alpha >= 0 and min_delta >= 0')
    if not 0 < settings['threshold'] < 1:
        raise ValueError('threshold must be between 0 and 1')
    if not settings['seeds'] or len(settings['seeds']) != len(set(settings['seeds'])):
        raise ValueError('Use a nonempty list of distinct seeds')
    signals = settings['custom_signals'] or SIGNAL_GROUPS[settings['signal_group']]
    if not signals or len(signals) != len(set(signals)) or not set(signals) <= set(SIGNAL_GROUPS['all_9']):
        raise ValueError('Use distinct sensor signals from all_9; IDs/labels/context are excluded')
    return list(signals)


def load_windows(signals, dataset='cleaned'):
    """Read original training/validation windows; recover exactly their raw samples."""
    directory = ROOT / 'Dataset' / dataset
    manifest = json.loads((directory / 'feature_manifest.json').read_text(encoding='utf-8'))
    window_samples = manifest['window_samples']
    if window_samples not in (10, 20) or manifest['include_incomplete']:
        raise ValueError('Use completed-run prepared data with 10 or 20 readings per window')
    rows = {split: read_rows(directory / f'{split}_features.csv')
            for split in ('train', 'validation')}
    expected = {'train': {1, 2, 3, 6, 8, 12, 14, 15}, 'validation': {9, 11, 13}}
    seen = set()
    protected = {directory / 'feature_manifest.json': hash_file(directory / 'feature_manifest.json')}
    for split, subset in rows.items():
        if {int(r['experiment_id']) for r in subset} != expected[split]:
            raise ValueError('This trainer requires the original experiment splits')
        if {r['split'] for r in subset} != {split}:
            raise ValueError('Incorrect split metadata')
        for row in subset:
            if row['window_id'] in seen:
                raise ValueError('Repeated window ID')
            seen.add(row['window_id'])
        path = directory / f'{split}_features.csv'
        protected[path] = hash_file(path)
    raw, labels = {}, {int(r['No']): r for r in read_rows(ROOT / 'Dataset/train.csv')}
    protected[ROOT / 'Dataset/train.csv'] = hash_file(ROOT / 'Dataset/train.csv')
    for experiment in sorted(expected['train'] | expected['validation']):
        path = ROOT / 'Dataset' / f'experiment_{experiment:02d}.csv'
        if hash_file(path) != manifest['source_sha256'][path.name]:
            raise ValueError(f'Raw source changed: {path.name}')
        raw[experiment] = read_rows(path)
        protected[path] = hash_file(path)
    values, targets = {}, {}
    for split, subset in rows.items():
        windows = []
        for row in subset:
            experiment = int(row['experiment_id'])
            start, end = int(row['start_sample']), int(row['end_sample'])
            if end - start + 1 != window_samples or int(row['n_samples']) != window_samples:
                raise ValueError('Window length differs')
            source = raw[experiment][start:end + 1]
            if len(source) != window_samples or any(r['Machining_Process'].strip().lower()
                                       != row['machining_process'].lower() for r in source):
                raise ValueError('Raw window or stage differs')
            window = np.array([[float(r[name]) for name in signals] for r in source])
            if not np.isfinite(window).all():
                raise ValueError('Missing or invalid raw signal value')
            # Confirm source alignment against already audited saved means.
            np.testing.assert_allclose(window.mean(axis=0),
                [float(row[f'{name}__mean']) for name in signals], atol=1e-10, rtol=0)
            expected_label = int(labels[experiment]['tool_condition'] == 'worn')
            if int(row['tool_worn']) != expected_label:
                raise ValueError('Window label differs from experiment label')
            windows.append(window)
        values[split] = np.array(windows)
        targets[split] = np.array([int(r['tool_worn']) for r in subset])
    for split in ('train', 'validation'):
        expected_count = sum(int(r['windows']) for r in manifest['split_summary'] if r['split'] == split)
        if len(values[split]) != expected_count:
            raise ValueError(f'Window count does not match manifest: {split}')
    return values, targets, rows, protected


class TemporalCNN:
    def __init__(self, channels, seed, settings):
        self.settings = dict(settings)
        self.activation = settings.get('activation', 'relu')
        self.negative_slope = settings.get('negative_slope', .01)
        self.pooling = 'mean'
        if settings.get('pooling', 'mean') != 'mean':
            raise ValueError('Only the retained mean-pooling CNN is supported')
        if self.activation not in ('relu', 'leaky_relu'):
            raise ValueError('Activation must be relu or leaky_relu')
        if not np.isfinite(self.negative_slope) or not 0 < self.negative_slope < 1:
            raise ValueError('Leaky ReLU slope must be between zero and one')
        self.rng = np.random.default_rng(seed)
        k, f = settings['kernel_size'], settings['filters']
        self.parameters = [
            self.rng.normal(0, np.sqrt(2 / (k * channels)), (k, channels, f)),
            np.zeros(f),
            self.rng.normal(0, np.sqrt(1 / f), (f, 1)),
            np.zeros(1),
        ]
        self.optimizer = Adam(self.parameters, rate=settings['learning_rate'])

    def activate(self, values):
        if self.activation == 'leaky_relu':
            return np.where(values > 0, values, self.negative_slope * values)
        return np.maximum(values, 0)

    def activation_gradient(self, values):
        if self.activation == 'leaky_relu':
            return np.where(values > 0, 1., self.negative_slope)
        return values > 0

    def forward(self, values):
        """B x N x C -> B x (N-K+1) x F -> B x F -> B x 1 logits."""
        kernels, bias, output_weights, output_bias = self.parameters
        k = len(kernels)
        patches = np.stack([values[:, i:i + k, :] for i in range(values.shape[1] - k + 1)], axis=1)
        z = np.einsum('btkc,kcf->btf', patches, kernels) + bias
        hidden = self.activate(z)
        pooled = hidden.mean(axis=1)
        return pooled @ output_weights + output_bias, (patches, z, pooled)

    def loss_gradients(self, values, labels, training_size, sample_weight=None):
        logits, (patches, z, pooled) = self.forward(values)
        kernels, _, output_weights, _ = self.parameters
        target = np.asarray(labels).reshape(-1, 1)
        alpha = self.settings['alpha']
        # Weights affect classification loss; L2 regularisation stays unchanged.
        weights = (
        np.ones_like(target, dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float).reshape(-1, 1)
        )

        loss = float(
        np.mean(weights * (np.logaddexp(0, logits) - target * logits))
        + alpha / (2 * training_size)
            * (np.sum(kernels ** 2) + np.sum(output_weights ** 2))
        )

        delta = weights * (sigmoid(logits) - target) / len(values)
        pooled_delta = delta @ output_weights.T
        conv_delta = pooled_delta[:, None, :] / z.shape[1] * self.activation_gradient(z)
        gradients = [np.einsum('btkc,btf->kcf', patches, conv_delta)
                     + alpha / training_size * kernels,
                     conv_delta.sum(axis=(0, 1)),
                     pooled.T @ delta + alpha / training_size * output_weights,
                     delta.sum(axis=0)]
        return loss, gradients

    def train_epoch(self, values, labels):
        unworn_weight = self.settings.get('unworn_weight', 1.0)
        worn_weight = self.settings.get('worn_weight', 1.0)
        class_weights = np.array([unworn_weight, worn_weight], dtype=float)
        if not np.isfinite(class_weights).all() or np.any(class_weights <= 0):
            raise ValueError('Class weights must be finite and positive')
        weights = np.where(np.asarray(labels) == 0, unworn_weight, worn_weight)
        weights = weights / weights.mean()  # Normalize across this training fold.
        order = self.rng.permutation(len(values))
        for start in range(0, len(values), self.settings['batch_size']):
            batch = order[start:start + self.settings['batch_size']]
            _, gradients = self.loss_gradients(values[batch], labels[batch], len(values),
                                                sample_weight=weights[batch])
            self.optimizer.update(self.parameters, gradients)

    def predict(self, values):
        return sigmoid(self.forward(values)[0]).ravel()


def fit_member(train, train_y, validation, validation_y, seed, settings):
    model = TemporalCNN(train.shape[2], seed, settings)
    best, best_loss, best_epoch = None, float('inf'), 0
    patience_reference, stale, history = float('inf'), 0, []
    for epoch in range(1, settings['max_epochs'] + 1):
        model.train_epoch(train, train_y)
        train_loss = binary_log_loss(train_y, model.predict(train))
        validation_loss = binary_log_loss(validation_y, model.predict(validation))
        if not np.isfinite([train_loss, validation_loss]).all():
            raise ValueError('Nonfinite training loss')
        history.append({'epoch': epoch, 'train_loss': train_loss, 'validation_loss': validation_loss})
        if validation_loss < best_loss:
            best, best_loss, best_epoch = copy.deepcopy(model), validation_loss, epoch
        if validation_loss < patience_reference - settings['min_delta']:
            patience_reference, stale = validation_loss, 0
        else:
            stale += 1
        if stale >= settings['patience']:
            break
    return best, {'seed': seed, 'best_epoch': best_epoch, 'history': history}


def score(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    tn = int(np.sum((labels == 0) & ~predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    tp = int(np.sum((labels == 1) & predicted))
    divide = lambda a, b: a / b if b else 0.0
    both = bool(np.any(labels == 0) and np.any(labels == 1))
    return {'confusion_matrix': [[tn, fp], [fn, tp]], 'windows': len(labels),
            'accuracy': divide(tn + tp, len(labels)),
            'unworn_recall': divide(tn, tn + fp) if tn + fp else None,
            'worn_recall': divide(tp, tp + fn) if tp + fn else None,
            'balanced_accuracy': (divide(tn, tn + fp) + divide(tp, tp + fn)) / 2 if both else None,
            'macro_f1': (divide(2 * tn, 2 * tn + fp + fn)
                         + divide(2 * tp, 2 * tp + fp + fn)) / 2 if both else None}


def train(settings):
    signals = validate_settings(settings)
    values, labels, rows, protected = load_windows(signals, dataset=settings['dataset'])
    # One mean/scale per channel; fit on training samples across all training windows.
    channels = len(signals)
    scaler = StandardScaler().fit(values['train'].reshape(-1, channels))
    scaled = {split: scaler.transform(x.reshape(-1, channels)).reshape(x.shape)
              for split, x in values.items()}
    print('Signals:', signals, flush=True)
    print('Training settings:', {key: settings[key] for key in (
        'filters', 'kernel_size', 'learning_rate', 'batch_size', 'alpha',
        'max_epochs', 'patience', 'min_delta', 'seeds', 'threshold', 'activation', 'negative_slope')}, flush=True)
    print('Shapes:', {split: list(x.shape) for split, x in scaled.items()}, flush=True)
    members, curves, seed_results = [], [], []
    for seed in settings['seeds']:
        model, curve = fit_member(scaled['train'], labels['train'], scaled['validation'],
                                  labels['validation'], seed, settings)
        members.append(model)
        curves.append(curve)
        result = score(labels['validation'], model.predict(scaled['validation']), settings['threshold'])
        seed_results.append({'seed': seed, 'metrics': result})
        print(f"Seed {seed}: restored epoch {curve['best_epoch']}; validation macro F1 {result['macro_f1']:.3f}", flush=True)
    probabilities = np.mean([member.predict(scaled['validation']) for member in members], axis=0)
    validation = score(labels['validation'], probabilities, settings['threshold'])
    per_experiment = {}
    for experiment in (9, 11, 13):
        mask = np.array([int(row['experiment_id']) == experiment for row in rows['validation']])
        per_experiment[str(experiment)] = score(labels['validation'][mask], probabilities[mask], settings['threshold'])
    assert all(hash_file(path) == digest for path, digest in protected.items())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = ROOT / settings['output'] / stamp
    folder.mkdir(parents=True, exist_ok=False)
    export = {'settings': settings, 'signals': signals,
              'channel_mean': scaler.mean_.tolist(), 'channel_scale': scaler.scale_.tolist(),
              'architecture': f'valid Conv1D, stride 1 -> {members[0].activation} -> {members[0].pooling} pooling -> sigmoid',
              'input_shape': list(values['train'].shape[1:]), 'parameter_order': ['kernels_K_C_F', 'conv_bias_F', 'output_weights_F_1', 'output_bias_1'],
              'members': [[p.tolist() for p in member.parameters] for member in members],
              'curves': curves}
    # Reload parameters into fresh objects without fitting; verify export parity.
    loaded_scores = []
    for parameters in export['members']:
        loaded = TemporalCNN(channels, 0, settings)
        loaded.parameters = [np.array(p) for p in parameters]
        loaded_scores.append(loaded.predict(scaled['validation']))
    np.testing.assert_allclose(np.mean(loaded_scores, axis=0), probabilities, atol=1e-12, rtol=0)
    save_json(folder / 'model.json', export)
    save_json(folder / 'metrics.json', {'settings': settings, 'signals': signals,
              'validation': validation, 'validation_by_experiment': per_experiment,
              'individual_seeds': seed_results,
              'protected_hashes': {str(p.relative_to(ROOT)): v for p, v in protected.items()},
              'notes': ['No test data loaded or evaluated.', 'Unweighted nine-signal CNN; validation-only metrics, not grouped monitoring results.',
                        'Repeated development-set comparisons limit independent evidence.']})
    with (folder / 'validation_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['window_id', 'experiment_id', 'actual', 'worn_score', 'prediction'])
        for row, p in zip(rows['validation'], probabilities):
            writer.writerow([row['window_id'], row['experiment_id'], row['tool_worn'], float(p), int(p >= settings['threshold'])])
    print('Validation:', json.dumps(validation))
    print('Saved:', folder)


def toy_checks():
    settings = dict(SETTINGS, filters=2, kernel_size=3, alpha=.2)
    model = TemporalCNN(2, 7, settings)
    model.parameters[1][:] = 5  # Stay away from ReLU kinks for numerical differentiation.
    values = np.random.default_rng(4).normal(size=(2, 6, 2))
    labels = np.array([0, 1])
    logits, (patches, _, _) = model.forward(values)
    assert patches.shape == (2, 4, 3, 2) and logits.shape == (2, 1)
    # Direct-loop convolution verifies the axis layout independently.
    direct = np.zeros((2, 4, 2))
    for batch in range(2):
        for time in range(4):
            for f in range(2):
                direct[batch, time, f] = np.sum(values[batch, time:time + 3] * model.parameters[0][:, :, f]) + model.parameters[1][f]
    np.testing.assert_allclose(model.forward(values)[1][1], direct, atol=1e-12)
    baseline_loss, baseline_gradients = model.loss_gradients(values, labels, 9)
    unit_loss, unit_gradients = model.loss_gradients(values, labels, 9, np.ones(2))
    np.testing.assert_allclose(baseline_loss, unit_loss)
    for baseline, unit in zip(baseline_gradients, unit_gradients):
        np.testing.assert_allclose(baseline, unit)
    weights = np.array([1.5, 1.0])
    weights /= weights.mean()
    _, gradients = model.loss_gradients(values, labels, 9, weights)
    maximum = 0.0
    for parameter, gradient in zip(model.parameters, gradients):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + 1e-6
            plus = model.loss_gradients(values, labels, 9, weights)[0]
            parameter[index] = original - 1e-6
            minus = model.loss_gradients(values, labels, 9, weights)[0]
            parameter[index] = original
            error = abs((plus - minus) / 2e-6 - gradient[index])
            maximum = max(maximum, error)
            assert error < 1e-6
    assert model.predict(values[:1]).shape == (1,)
    smoke = TemporalCNN(2, 7, dict(settings, unworn_weight=1.5, worn_weight=1.0))
    smoke.train_epoch(values, labels)  # Toy samples only; exercise batch weight wiring.
    assert all(np.isfinite(p).all() for p in smoke.parameters)
    scaler = StandardScaler().fit(values.reshape(-1, 2))
    transformed = scaler.transform(values.reshape(-1, 2)).reshape(values.shape)
    np.testing.assert_allclose(transformed.mean(axis=(0, 1)), [0, 0], atol=1e-12)
    assert np.allclose(scaler.mean_, values.mean(axis=(0, 1)))
    print(f'Toy convolution, shapes, channel scaling and gradient checks passed; max error {maximum:.3g}')
    print('No CNC data loaded or model trained.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='Toy checks only')
    action.add_argument('--train', action='store_true', help='Explicitly start training/validation')
    parser.add_argument('--group', choices=list(SIGNAL_GROUPS), help='Select a predefined signal group')
    parser.add_argument('--signals', nargs='+', help='Custom allowed signal names for one run')
    parser.add_argument('--learning-rate', type=float, help='Override Adam learning rate for this run')
    parser.add_argument('--kernel-size', type=int, help='Consecutive readings per filter (1 through 20)')
    parser.add_argument('--dataset', choices=['cleaned_10', 'cleaned'], help='One-second or legacy two-second windows')
    args = parser.parse_args()
    if args.group and args.signals:
        parser.error('Choose --group OR --signals')
    settings = dict(SETTINGS)
    if args.dataset:
        settings['dataset'] = args.dataset
    if args.group:
        settings['signal_group'] = args.group
        settings['custom_signals'] = None
    if args.signals:
        settings['custom_signals'] = args.signals
    if args.learning_rate is not None:
        if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error('--learning-rate must be finite and positive')
        settings['learning_rate'] = args.learning_rate
    if args.kernel_size is not None:
        if not 1 <= args.kernel_size <= 20:
            parser.error('--kernel-size must be between 1 and 20')
        settings['kernel_size'] = args.kernel_size
    if args.check:
        toy_checks()
    elif args.train:
        train(settings)
    else:
        parser.print_help()
