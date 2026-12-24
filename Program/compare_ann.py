"""Reusable ANN comparison. Edit SETTINGS, then run this file manually.

Nested mode selects candidates inside each outer training fold. Sweep mode is
exploratory. Neither mode evaluates the original test experiments or saves weights.
"""

import csv
import itertools
import json
from datetime import datetime, timezone

import numpy as np

from train_ann import ROOT, StandardScaler, TinyANN, load_data, matrix, targets
from validate_ann import PAIRS, TEST, threshold_summary


# EDIT HERE. Lists produce every combination; start with a small comparison.
SETTINGS = {
    'dataset': 'cleaned',             # 'cleaned' = 20 readings; 'cleaned_10' = 10
    'mode': 'nested',                 # 'nested' or exploratory 'sweep'
    'feature_key': 'compact_sensor_features',
    'feature_group': ['compact', 'without_output_current'],
    'batch_size': [32],
    'hidden_neurons': [8],
    'alpha': [1.0],
    'learning_rate': [0.003],
    'epochs': [20, 40, 80],
    'threshold': [0.50],
    'seeds': [7, 21, 42],
}

def candidates(settings):
    keys = ['hidden_neurons', 'alpha', 'learning_rate', 'epochs', 'threshold',
            'batch_size', 'feature_group']
    result = [dict(zip(keys, values)) for values in
              itertools.product(*(settings[key] for key in keys))]
    if not result:
        raise ValueError('Each comparison list must contain at least one value')
    for candidate in result:
        if (candidate['hidden_neurons'] < 1 or candidate['epochs'] < 1
                or candidate['alpha'] < 0 or candidate['learning_rate'] <= 0
                or not 0 < candidate['threshold'] < 1):
            raise ValueError(f'Invalid settings: {candidate}')
    return result


def configure_features(options, features):
    groups = {
        'compact': list(range(len(features))),
        'without_output_current': [index for index, name in enumerate(features)
                                   if not name.split('__')[0].endswith('_OutputCurrent')],
    }
    for candidate in options:
        indices = groups[candidate['feature_group']]
        if not indices:
            raise ValueError('Feature group is empty')
        candidate['feature_indices'] = indices
        candidate['feature_count'] = len(indices)
    return {group: [features[index] for index in indices] for group, indices in groups.items()}


def predict_fold(x_train, y_train, x_held, candidate, seeds):
    """Fit preprocessing and networks using this fold's training rows only."""
    x_train = x_train[:, candidate['feature_indices']]
    x_held = x_held[:, candidate['feature_indices']]
    scaler = StandardScaler().fit(x_train)
    train, held = scaler.transform(x_train), scaler.transform(x_held)
    scores = []
    for seed in seeds:
        model = TinyANN(train.shape[1], candidate['hidden_neurons'], seed,
                        alpha=candidate['alpha'], learning_rate=candidate['learning_rate'],
                        batch_size=candidate['batch_size'])
        for _ in range(candidate['epochs']):
            model.partial_fit(train, y_train)
        scores.append(model.predict_proba(held)[:, 1])
    return np.mean(scores, axis=0)


def evaluate_pairs(experiments, x, y, pairs, candidate, seeds):
    probabilities = np.full(len(y), np.nan)
    for pair in pairs:
        held = np.isin(experiments, pair)
        if not held.any() or len(set(y[~held])) != 2:
            raise ValueError(f'Invalid fold for pair {pair}')
        probabilities[held] = predict_fold(x[~held], y[~held], x[held], candidate, seeds)
    return threshold_summary(experiments, y, probabilities, candidate['threshold'])


def nested_comparison(experiments, x, y, options, seeds):
    folds = []
    for pair in PAIRS:
        held = np.isin(experiments, pair)
        inner_pairs = [other for other in PAIRS if other != pair]
        comparisons = []
        for candidate in options:
            score = evaluate_pairs(experiments[~held], x[~held], y[~held],
                                   inner_pairs, candidate, seeds)
            comparisons.append({'settings': candidate, 'metrics': score})
        # Stable ties retain the candidate order in SETTINGS.
        selected = max(comparisons, key=lambda item: (
            item['metrics']['macro_f1'], item['metrics']['balanced_accuracy']))
        candidate = selected['settings']
        probabilities = predict_fold(x[~held], y[~held], x[held], candidate, seeds)
        score = threshold_summary(experiments[held], y[held], probabilities,
                                  candidate['threshold'])
        folds.append({'held_pair': pair, 'selected_settings': candidate,
                      'inner_comparisons': comparisons, 'metrics': score})
        display = {key: value for key, value in candidate.items() if key != 'feature_indices'}
        print(f'Outer pair {pair}: {display}; macro F1 {score["macro_f1"]:.3f}', flush=True)
    # Aggregate counts because outer folds can use different decision thresholds.
    counts = np.sum([fold['metrics']['confusion_matrix'] for fold in folds], axis=0)
    (tn, fp), (fn, tp) = counts.tolist()
    divide = lambda a, b: a / b if b else 0.0
    aggregate = {
        'confusion_matrix': counts.tolist(),
        'macro_f1': (divide(2 * tn, 2 * tn + fp + fn)
                     + divide(2 * tp, 2 * tp + fp + fn)) / 2,
        'unworn_recall': divide(tn, tn + fp), 'worn_recall': divide(tp, tp + fn),
        'balanced_accuracy': (divide(tn, tn + fp) + divide(tp, tp + fn)) / 2,
        'experiments_correct': sum(fold['metrics']['experiments_correct'] for fold in folds),
    }
    return {'folds': folds, 'aggregate': aggregate}


def main():
    settings = SETTINGS.copy()
    if settings['mode'] not in ('nested', 'sweep') or not settings['seeds']:
        raise ValueError('Use nested/sweep mode and at least one seed')
    options = candidates(settings)
    manifest, rows = load_data(ROOT / 'Dataset' / settings['dataset'])
    development = rows['train'] + rows['validation']
    experiments = np.array([int(row['experiment_id']) for row in development])
    if set(experiments) & set(TEST):
        raise ValueError('Test experiments must not enter development data')
    features = manifest[settings['feature_key']]
    feature_groups = configure_features(options, features)
    x = matrix(development, features)
    y = targets(development)
    print(f"Mode: {settings['mode']}; window size: {manifest['window_samples']}; "
          f"candidates: {len(options)}; batch sizes: {settings['batch_size']}", flush=True)
    report = {'settings': settings, 'window_samples': manifest['window_samples'],
              'feature_groups': feature_groups,
              'test_experiments_excluded': list(TEST),
              'limitations': 'Prior manual decisions used these development experiments. '
              'Nested results reduce selection leakage for this configured search, '
              'but are not a fresh independent final test. Experiment 9 is training-only.'}
    if settings['mode'] == 'nested':
        report.update(nested_comparison(experiments, x, y, options, settings['seeds']))
        print('Nested aggregate:', report['aggregate'])
    else:
        report['comparisons'] = []
        for candidate in options:
            score = evaluate_pairs(experiments, x, y, PAIRS, candidate, settings['seeds'])
            report['comparisons'].append({'settings': candidate, 'metrics': score})
            print(candidate, f"macro F1 {score['macro_f1']:.3f}",
                  'confusion matrix', score['confusion_matrix'], flush=True)
    output = ROOT / 'Results' / 'comparisons'
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = output / f"{settings['mode']}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    items = report.get('comparisons', report.get('folds', []))
    with path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pair', 'settings', 'macro_f1', 'balanced_accuracy',
                         'unworn_recall', 'worn_recall', 'FP', 'FN'])
        for item in items:
            score = item['metrics']
            (tn, fp), (fn, tp) = score['confusion_matrix']
            writer.writerow([item.get('held_pair', 'all pairs'),
                             json.dumps(item.get('settings', item.get('selected_settings'))),
                             score['macro_f1'], score['balanced_accuracy'],
                             tn / (tn + fp) if tn + fp else 0, score['recall'], fp, fn])
    print(f'Saved comparison report: {path}')


if __name__ == '__main__':
    main()
