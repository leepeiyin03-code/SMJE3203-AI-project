"""Train small CNC tool-wear ANNs and export a browser-compatible ensemble.

Run with a Python containing NumPy: python Program/train_ann.py
See TRAINING.md for the installed runtime, experiment protocol and limitations.
"""

import argparse
import copy
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (7, 21, 42)
THRESHOLD = 0.5
ALPHA = 0.01
FORBIDDEN_FEATURES = {
    "experiment_id", "split", "tool_condition", "tool_worn", "window_id",
    "start_sample", "end_sample", "n_samples", "sample_index",
    "machining_finalized", "passed_visual_inspection", "feedrate", "clamp_pressure",
    "machining_process",
}


def sigmoid(values):
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def binary_log_loss(y, probability):
    p = np.clip(np.asarray(probability, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def confusion(y, predicted):
    y, predicted = np.asarray(y, dtype=int), np.asarray(predicted, dtype=int)
    return np.asarray([[np.sum((y == truth) & (predicted == guess))
                        for guess in (0, 1)] for truth in (0, 1)], dtype=int)


class StandardScaler:
    """Population standardization, fitted explicitly on training values only."""
    def fit(self, values):
        self.mean_ = np.mean(values, axis=0)
        self.scale_ = np.std(values, axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.n_samples_seen_ = len(values)
        return self

    def transform(self, values):
        return (np.asarray(values) - self.mean_) / self.scale_


class Adam:
    """Persistent Adam moments and timestep, with standard bias correction."""
    def __init__(self, parameters, rate=0.003):
        self.rate, self.step = rate, 0
        self.first = [np.zeros_like(parameter) for parameter in parameters]
        self.second = [np.zeros_like(parameter) for parameter in parameters]

    def update(self, parameters, gradients):
        self.step += 1
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
            if not np.isfinite(gradient).all():
                raise ValueError("Non-finite training gradient")
            self.first[index] = 0.9 * self.first[index] + 0.1 * gradient
            self.second[index] = 0.999 * self.second[index] + 0.001 * gradient * gradient
            corrected_first = self.first[index] / (1 - 0.9 ** self.step)
            corrected_second = self.second[index] / (1 - 0.999 ** self.step)
            parameter -= self.rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)
            if not np.isfinite(parameter).all():
                raise ValueError("Non-finite model parameter")


def ann_loss_gradients(values, y, parameters, alpha, training_size):
    """Stable binary cross-entropy plus alpha/(2*n_train) weight penalty."""
    w1, b1, w2, b2 = parameters
    preactivation = values @ w1 + b1
    hidden = np.maximum(preactivation, 0)
    logits = hidden @ w2 + b2
    target = np.asarray(y, dtype=float).reshape(-1, 1)
    loss = float(np.mean(np.logaddexp(0, logits) - target * logits)
                 + alpha / (2 * training_size) * (np.sum(w1 * w1) + np.sum(w2 * w2)))
    output_delta = (sigmoid(logits) - target) / len(values)
    dw2 = hidden.T @ output_delta + alpha / training_size * w2
    db2 = output_delta.sum(axis=0)
    hidden_delta = (output_delta @ w2.T) * (preactivation > 0)
    dw1 = values.T @ hidden_delta + alpha / training_size * w1
    db1 = hidden_delta.sum(axis=0)
    return loss, [dw1, db1, dw2, db2]


class TinyANN:
    def __init__(self, input_count, units, seed):
        self.rng = np.random.default_rng(seed)
        self.coefs_ = [self.rng.normal(0, np.sqrt(2 / input_count), (input_count, units)),
                       self.rng.normal(0, np.sqrt(1 / units), (units, 1))]
        self.intercepts_ = [np.zeros(units), np.zeros(1)]
        self.parameters = [self.coefs_[0], self.intercepts_[0], self.coefs_[1], self.intercepts_[1]]
        self.optimizer = Adam(self.parameters)

    def partial_fit(self, values, y, classes=None):
        indices = self.rng.permutation(len(values))
        for offset in range(0, len(values), 32):
            batch = indices[offset:offset + 32]
            _, gradients = ann_loss_gradients(values[batch], y[batch], self.parameters, ALPHA, len(values))
            self.optimizer.update(self.parameters, gradients)
        return self

    def predict_proba(self, values):
        hidden = np.maximum(values @ self.coefs_[0] + self.intercepts_[0], 0)
        p = sigmoid(hidden @ self.coefs_[1] + self.intercepts_[1]).ravel()
        return np.column_stack((1 - p, p))


class LogisticBaseline:
    """Fixed training-only sigmoid baseline; no validation-based stopping."""
    def fit(self, values, y):
        self.weights = np.zeros((values.shape[1], 1))
        self.bias = np.zeros(1)
        parameters = [self.weights, self.bias]
        optimizer = Adam(parameters)
        target = np.asarray(y, dtype=float).reshape(-1, 1)
        for _ in range(1000):
            delta = (sigmoid(values @ self.weights + self.bias) - target) / len(values)
            gradients = [values.T @ delta + 1 / len(values) * self.weights, delta.sum(axis=0)]
            optimizer.update(parameters, gradients)
        return self

    def predict_proba(self, values):
        p = sigmoid(values @ self.weights + self.bias).ravel()
        return np.column_stack((1 - p, p))


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def load_data(directory):
    manifest = json.loads((directory / "feature_manifest.json").read_text(encoding="utf-8"))
    rows = {split: read_rows(directory / f"{split}_features.csv")
            for split in ("train", "validation", "test")}
    group_sets = {}
    window_ids = set()
    for split, subset in rows.items():
        if not subset or {row["split"] for row in subset} != {split}:
            raise ValueError(f"Missing or inconsistent split: {split}")
        if {int(row["tool_worn"]) for row in subset} != {0, 1}:
            raise ValueError(f"Both classes are required in {split}")
        group_sets[split] = {int(row["experiment_id"]) for row in subset}
        for row in subset:
            if row["window_id"] in window_ids:
                raise ValueError("Repeated window ID across input files")
            window_ids.add(row["window_id"])
    if any(group_sets[a] & group_sets[b] for a, b in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Experiment leakage between data splits")
    for key in ("compact_sensor_features", "recommended_sensor_features"):
        validate_features(manifest[key])
    return manifest, rows


def validate_features(features):
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature list must be nonempty and unique")
    if set(features) & FORBIDDEN_FEATURES or any("__" not in name for name in features):
        raise ValueError("Only window sensor statistics are model inputs")


def matrix(rows, features):
    validate_features(features)
    values = np.asarray([[float(row[name]) for name in features] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Model inputs contain missing or non-finite measurements")
    return values


def targets(rows):
    return np.asarray([int(row["tool_worn"]) for row in rows], dtype=int)


def metrics(y, probabilities):
    predicted = np.asarray(probabilities) >= THRESHOLD
    counts = confusion(y, predicted)
    tn, fp, fn, tp = counts.ravel().tolist()
    divide = lambda numerator, denominator: numerator / denominator if denominator else 0.0
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    worn_f1 = divide(2 * tp, 2 * tp + fp + fn)
    unworn_f1 = divide(2 * tn, 2 * tn + fp + fn)
    return {
        "accuracy": divide(tp + tn, len(y)),
        "balanced_accuracy": (recall + divide(tn, tn + fp)) / 2,
        "macro_f1": (worn_f1 + unworn_f1) / 2,
        "precision": precision,
        "recall": recall,
        "f1": worn_f1,
        "log_loss": binary_log_loss(y, probabilities),
        "confusion_matrix": counts.tolist(),
        "n_windows": int(len(y)),
    }


def train_member(x_train, y_train, x_validation, y_validation, units, seed,
                 max_epochs=300, patience=30, min_delta=1e-4):
    model = TinyANN(x_train.shape[1], units, seed)
    best_model = None
    best_loss = float("inf")
    best_epoch = 0
    patience_reference = float("inf")
    stale = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.partial_fit(x_train, y_train, classes=np.array([0, 1]))
        train_probabilities = model.predict_proba(x_train)[:, 1]
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        train_loss = binary_log_loss(y_train, train_probabilities)
        validation_loss = binary_log_loss(y_validation, validation_probabilities)
        if not np.isfinite([train_loss, validation_loss]).all():
            raise ValueError("Training diverged to a non-finite loss")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_loss": validation_loss})
        if validation_loss < best_loss:
            best_model = copy.deepcopy(model)
            best_loss, best_epoch = validation_loss, epoch
        if validation_loss < patience_reference - min_delta:
            patience_reference = validation_loss
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    return best_model, {"seed": seed, "history": history, "best_epoch": best_epoch}


def ensemble_probability(members, scaled_values):
    return np.mean([member.predict_proba(scaled_values)[:, 1] for member in members], axis=0)


def export_model(features, scaler, members):
    return {
        "features": list(features), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "members": [{"coefs": [weight.tolist() for weight in member.coefs_],
                     "intercepts": [bias.tolist() for bias in member.intercepts_],
                     "activation": "relu"} for member in members],
        "threshold": THRESHOLD,
    }


def portable_probability(model, values):
    """Independent scalar inference, following the exact browser JSON layout."""
    standardized = [(float(value) - mean) / scale for value, mean, scale in
                    zip(values, model["mean"], model["scale"], strict=True)]
    probabilities = []
    for member in model["members"]:
        hidden = [max(0.0, bias + sum(value * row[j] for value, row in
                                    zip(standardized, member["coefs"][0], strict=True)))
                  for j, bias in enumerate(member["intercepts"][0])]
        logit = member["intercepts"][1][0] + sum(
            value * weight[0] for value, weight in zip(hidden, member["coefs"][1], strict=True))
        # Stable sigmoid for large positive/negative logits.
        if logit >= 0:
            probability = 1.0 / (1.0 + np.exp(-logit))
        else:
            exponential = np.exp(logit)
            probability = exponential / (1.0 + exponential)
        probabilities.append(float(probability))
    return sum(probabilities) / len(probabilities)


def json_write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def run(data_directory, output_directory, max_epochs=300):
    started = time.perf_counter()
    manifest, rows = load_data(data_directory)
    configurations = [
        {"name": "Compact ANN · 8 neurons", "feature_key": "compact_sensor_features", "units": 8},
        {"name": "Compact ANN · 16 neurons", "feature_key": "compact_sensor_features", "units": 16},
        {"name": "Extended ANN · 8 neurons", "feature_key": "recommended_sensor_features", "units": 8},
    ]
    y_train, y_validation = targets(rows["train"]), targets(rows["validation"])
    comparison, fitted = [], []
    # No test predictions, losses, or scores are computed in this selection loop.
    for configuration in configurations:
        features = manifest[configuration["feature_key"]]
        raw_train = matrix(rows["train"], features)
        raw_validation = matrix(rows["validation"], features)
        scaler = StandardScaler().fit(raw_train)
        x_train, x_validation = scaler.transform(raw_train), scaler.transform(raw_validation)
        members, curves, seed_metrics = [], [], []
        for seed in SEEDS:
            model, curve = train_member(x_train, y_train, x_validation, y_validation,
                                        configuration["units"], seed, max_epochs=max_epochs)
            score = metrics(y_validation, model.predict_proba(x_validation)[:, 1])
            print(f"{configuration['name']} / seed {seed}: best epoch {curve['best_epoch']}, "
                  f"validation macro F1 {score['macro_f1']:.4f}", flush=True)
            members.append(model)
            curves.append(curve)
            seed_metrics.append({"seed": seed, "best_epoch": curve["best_epoch"],
                                 "epochs_run": len(curve["history"]), "metrics": score})
        f1s = [entry["metrics"]["macro_f1"] for entry in seed_metrics]
        comparison.append({
            "name": configuration["name"], "feature_count": len(features),
            "hidden_units": configuration["units"],
            "validation_macro_f1_mean": float(np.mean(f1s)),
            "validation_macro_f1_std": float(np.std(f1s)),
            "validation_balanced_accuracy_mean": float(np.mean(
                [entry["metrics"]["balanced_accuracy"] for entry in seed_metrics])),
            "parameter_count_per_member": (len(features) + 1) * configuration["units"]
                + configuration["units"] + 1,
            "runs": seed_metrics,
        })
        fitted.append({"features": features, "scaler": scaler, "members": members, "curves": curves})
    chosen_index = max(range(len(comparison)), key=lambda index: (
        comparison[index]["validation_macro_f1_mean"],
        comparison[index]["validation_balanced_accuracy_mean"],
        -comparison[index]["parameter_count_per_member"],
    ))
    chosen = comparison[chosen_index]
    trained = fitted[chosen_index]
    selected = {key: chosen[key] for key in ("name", "feature_count", "hidden_units")}
    selected.update({"seeds": list(SEEDS), "ensemble_members": len(SEEDS),
                     "selection_rule": "Highest mean validation macro F1 across seeds; ties by mean balanced accuracy, then fewer parameters. Selected configuration uses the mean probability of all three seeds.",
                     "threshold": THRESHOLD, "metrics": {}})
    portable = export_model(trained["features"], trained["scaler"], trained["members"])
    # Baseline settings are fixed in advance; no test-based tuning.
    baseline_features = manifest["compact_sensor_features"]
    baseline_scaler = StandardScaler().fit(matrix(rows["train"], baseline_features))
    baseline_model = LogisticBaseline()
    baseline_model.fit(baseline_scaler.transform(matrix(rows["train"], baseline_features)), y_train)
    baseline = {"name": "Logistic regression", "feature_count": len(baseline_features),
                "L2_strength": 1.0, "epochs": 1000, "metrics": {}}
    all_windows, per_experiment = [], []
    maximum_parity_error = 0.0
    for split in ("train", "validation", "test"):
        subset = rows[split]
        raw_values = matrix(subset, trained["features"])
        probabilities = ensemble_probability(trained["members"], trained["scaler"].transform(raw_values))
        selected["metrics"][split] = metrics(targets(subset), probabilities)
        baseline_probabilities = baseline_model.predict_proba(
            baseline_scaler.transform(matrix(subset, baseline_features)))[:, 1]
        baseline["metrics"][split] = metrics(targets(subset), baseline_probabilities)
        for row, values, probability in zip(subset, raw_values, probabilities, strict=True):
            parity_error = abs(portable_probability(portable, values) - float(probability))
            maximum_parity_error = max(maximum_parity_error, parity_error)
            all_windows.append({
                "id": row["window_id"], "experiment_id": int(row["experiment_id"]), "split": split,
                "label": int(row["tool_worn"]), "features": values.tolist(),
                "probability": float(probability), "prediction": int(probability >= THRESHOLD),
                "stage": row["machining_process"], "start_sample": int(row["start_sample"]),
                "end_sample": int(row["end_sample"]), "feedrate": float(row["feedrate"]),
                "clamp_pressure": float(row["clamp_pressure"]),
            })
        for experiment in sorted({int(row["experiment_id"]) for row in subset}):
            mask = np.asarray([int(row["experiment_id"]) == experiment for row in subset])
            y = targets(subset)[mask]
            p = probabilities[mask]
            per_experiment.append({
                "experiment_id": experiment, "split": split, "label": int(y[0]),
                "windows": int(len(y)), "accuracy": float(np.mean(y == (p >= THRESHOLD))),
                "mean_worn_probability": float(np.mean(p)),
                "experiment_prediction": int(float(np.mean(p)) >= THRESHOLD),
                "confusion_matrix": confusion(y, p >= THRESHOLD).tolist(),
            })
    if maximum_parity_error > 1e-10:
        raise ValueError(f"Portable model predictions differ: {maximum_parity_error}")
    summary = {
        "cleaned_readings": manifest["cleaned_readings"], "windows": sum(map(len, rows.values())),
        "split_counts": {key: len(value) for key, value in rows.items()},
        "experiment_counts": {key: len({row["experiment_id"] for row in value}) for key, value in rows.items()},
        "split_experiments": {key: sorted({int(row["experiment_id"]) for row in value}) for key, value in rows.items()},
        "window_samples": manifest["window_samples"],
        "window_seconds": manifest["window_duration_seconds"],
        "candidate_features": len(manifest["candidate_sensor_features"]),
        "nonconstant_features": len(manifest["recommended_sensor_features"]),
        "compact_features": len(manifest["compact_sensor_features"]),
    }
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "implementation": "NumPy dense ANN with explicit Adam/backprop", "elapsed_seconds": time.perf_counter() - started,
        "max_epochs": max_epochs, "patience": 30, "min_delta": 1e-4, "L2_alpha": ALPHA,
        "batch_size": 32, "learning_rate": 0.003, "early_stopping": "Explicit validation loss; restore minimum-loss epoch; no internal random split",
        "scaler_fit_split": "train", "test_used_for_selection": False,
        "portable_max_probability_error": maximum_parity_error,
        "input_sha256": {name: hashlib.sha256((data_directory / name).read_bytes()).hexdigest()
                         for name in ("feature_manifest.json", "train_features.csv", "validation_features.csv", "test_features.csv")},
        "limitations": [
            "Only 14 independent completed experiments; eight training runs.",
            "Windows from the same experiment are correlated.",
            "One fixed validation split; grouped cross-validation has not yet been performed.",
            "The spindle-speed cutoff of 40 is a heuristic.",
            "Probabilities are uncalibrated model scores, not a physical percentage of tool wear.",
            "The test set was evaluated after selecting the model; do not retune using its results.",
        ],
    }
    payload = {"metadata": metadata, "data_summary": summary, "comparison": comparison,
               "selected": selected, "baseline": baseline, "model": portable,
               "windows": all_windows, "curves": trained["curves"], "per_experiment": per_experiment}
    output_directory.mkdir(parents=True, exist_ok=True)
    json_write(output_directory / "dashboard-data.json", payload)
    json_write(output_directory / "metrics.json", {key: payload[key] for key in
               ("metadata", "data_summary", "comparison", "selected", "baseline")})
    json_write(output_directory / "per-experiment.json", per_experiment)
    arrays = {"mean": trained["scaler"].mean_, "scale": trained["scaler"].scale_,
              "features": np.asarray(trained["features"]),
              "baseline_mean": baseline_scaler.mean_, "baseline_scale": baseline_scaler.scale_,
              "baseline_weights": baseline_model.weights, "baseline_bias": baseline_model.bias}
    for index, member in enumerate(trained["members"]):
        arrays.update({f"member_{index}_w1": member.coefs_[0], f"member_{index}_b1": member.intercepts_[0],
                       f"member_{index}_w2": member.coefs_[1], f"member_{index}_b2": member.intercepts_[1]})
    np.savez_compressed(output_directory / "model.npz", **arrays)
    with (output_directory / "predictions.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "experiment_id", "split", "label", "prediction", "probability"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in all_windows)
    print("\nSELECTED", selected["name"], flush=True)
    for split, score in selected["metrics"].items():
        print(split, json.dumps(score), flush=True)
    print("BASELINE TEST", json.dumps(baseline["metrics"]["test"]), flush=True)
    print(f"Saved results to {output_directory}; elapsed {metadata['elapsed_seconds']:.1f}s", flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Dataset" / "cleaned")
    parser.add_argument("--output", type=Path, default=ROOT / "Results")
    parser.add_argument("--max-epochs", type=int, default=300)
    arguments = parser.parse_args()
    if arguments.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    run(arguments.data.resolve(), arguments.output.resolve(), arguments.max_epochs)


if __name__ == "__main__":
    main()
