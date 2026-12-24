"""Check the selected ANN on five pairs of experiments, and test whether clamp pressure explains its errors.

    python Program/validate_ann.py

Uses the ANN from train_ann.py: 36 compact inputs, 16 ReLU units, three seeds averaged.
Models are trained and scored only on the 11 development experiments. The test experiments
(10, 17 and 18) are never predicted here. Only their cutting conditions and average
readings are described, next to the test result already saved in Results/metrics.json.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from train_ann import (ROOT, SEEDS, LogisticBaseline, StandardScaler, TinyANN, json_write, load_data,
                       matrix, metrics, targets)

# (unworn, worn) experiments cut with the same feed rate and clamp pressure.
PAIRS = [(1, 6), (2, 8), (3, 15), (11, 13), (12, 14)]
TEST = (10, 17, 18)
LONGER = (100, 300)
THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.30, 0.701, 0.05))
EXPLAINED = ("S1_OutputPower__mean", "S1_OutputCurrent__mean", "X1_OutputCurrent__mean")


def fit_ann(x_train, y_train, x_held, epochs, units=16):
    """Average score of three networks. The scaler sees training windows only."""
    scaler, scores = StandardScaler().fit(x_train), []
    for seed in SEEDS:
        model = TinyANN(x_train.shape[1], units, seed)
        for _ in range(epochs):
            model.partial_fit(scaler.transform(x_train), y_train)
        scores.append(model.predict_proba(scaler.transform(x_held))[:, 1])
    return np.mean(scores, axis=0)


def fit_logistic(x_train, y_train, x_held):
    scaler = StandardScaler().fit(x_train)
    return LogisticBaseline().fit(scaler.transform(x_train), y_train).predict_proba(scaler.transform(x_held))[:, 1]


def held_out(experiments, groups, x, y, fit):
    """Score each group with a model that never trained on any experiment in it."""
    result = np.full(len(y), np.nan)
    for group in groups:
        held = np.isin(experiments, group)
        if len(set(y[~held])) != 2 or not held.any():
            raise ValueError(f"Cannot hold out {group}")
        result[held] = fit(x[~held], y[~held], x[held])
    return result


def summary(experiments, y, scores):
    used = ~np.isnan(scores)
    result = metrics(y[used], scores[used])
    result["experiments"] = [{
        "experiment_id": int(e), "label": int(y[experiments == e][0]), "windows": int(np.sum(experiments == e)),
        "window_accuracy": float(np.mean((scores[experiments == e] >= .5) == y[experiments == e])),
        "mean_worn_score": float(np.mean(scores[experiments == e])),
        "correct": bool((np.mean(scores[experiments == e]) >= .5) == y[experiments == e][0]),
    } for e in sorted(set(experiments[used]))]
    result["experiments_correct"] = sum(e["correct"] for e in result["experiments"])
    return result


def threshold_summary(experiments, y, scores, threshold):
    """Summarize out-of-fold predictions at a proposed probability threshold."""
    used = ~np.isnan(scores)
    experiment_ids, labels, probabilities = experiments[used], y[used], scores[used]
    predicted = probabilities >= threshold
    tn = int(np.sum((labels == 0) & ~predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    tp = int(np.sum((labels == 1) & predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    unworn_recall = tn / (tn + fp) if tn + fp else 0.0
    worn_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    unworn_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    by_experiment = []
    for experiment_id in sorted(set(experiment_ids)):
        mask = experiment_ids == experiment_id
        mean_score = float(np.mean(probabilities[mask]))
        label = int(labels[mask][0])
        window_accuracy = float(np.mean(predicted[mask] == labels[mask]))
        by_experiment.append({
            "experiment_id": int(experiment_id), "label": label,
            "windows": int(np.sum(mask)), "window_accuracy": window_accuracy,
            "mean_worn_score": mean_score,
            "correct": bool((mean_score >= threshold) == bool(label)),
        })
    return {
        "threshold": float(threshold),
        "accuracy": (tn + tp) / len(labels) if len(labels) else 0.0,
        "balanced_accuracy": (recall + unworn_recall) / 2,
        "macro_f1": (worn_f1 + unworn_f1) / 2,
        "precision": precision, "recall": recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "false_worn_alarms": fp, "missed_worn_windows": fn,
        "n_windows": int(len(labels)), "experiments": by_experiment,
        "experiments_correct": sum(item["correct"] for item in by_experiment),
    }


def pressure_check(experiments, pressure, x, y, epochs):
    """Unseen against seen clamp pressure, with the same number of training experiments each time.

    To score the 3 bar pairs, train on seven experiments: either all at 4 bar, or a mix.
    To score the 4 bar pairs, train on four: either all at 3 bar, or one pair of each.
    """
    all_experiments = sorted(pressure)
    pairs_at = lambda p: [pair for pair in PAIRS if pressure[pair[0]] == p]
    low, high = pairs_at(3.0), pairs_at(4.0)
    unseen_plans = [(pair, [e for e in all_experiments if pressure[e] != p]) for p, pairs in ((3.0, low), (4.0, high)) for pair in pairs]
    seen_plans = [(pair, [e for e in all_experiments if e not in pair + other]) for pair in low for other in high]
    seen_plans += [(pair, list(near + other)) for pair in high for other in low for near in high if near != pair]
    result = {}
    for name, plans in (("unseen", unseen_plans), ("seen", seen_plans)):
        collected = {}
        for pair, training in plans:
            if set(pair) & set(training):
                raise ValueError("A scored experiment is in the training set")
            fit, held = np.isin(experiments, training), np.isin(experiments, pair)
            scored = metrics(y[held], fit_ann(x[fit], y[fit], x[held], epochs))
            collected.setdefault(pair, []).append((scored["macro_f1"], scored["recall"], len(training)))
        by_pair = [{"pair": pair, "clamp_pressure": pressure[pair[0]], "models": len(v), "training_experiments": v[0][2],
                    "macro_f1": float(np.mean([a[0] for a in v])), "recall": float(np.mean([a[1] for a in v]))} for pair, v in sorted(collected.items())]
        result[name] = {"macro_f1": float(np.mean([b["macro_f1"] for b in by_pair])), "recall": float(np.mean([b["recall"] for b in by_pair])), "pairs": by_pair}
    return result


def conditions(rows):
    """Which cutting conditions each split contains, and what the readings look like at each pressure."""
    table = {}
    for split, subset in rows.items():
        for row in subset:
            table.setdefault(int(row["experiment_id"]), {
                "split": split, "tool": row["tool_condition"], "feedrate": float(row["feedrate"]),
                "clamp_pressure": float(row["clamp_pressure"]), "rows": []})["rows"].append(row)
    result = []
    for experiment, entry in sorted(table.items()):
        subset = entry.pop("rows")
        result.append({"experiment_id": experiment, **entry, "windows": len(subset),
                       **{name: statistics.fmean(float(row[name]) for row in subset) for name in EXPLAINED}})
    return result


def run(data, results):
    manifest, rows = load_data(data)
    saved = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    chosen = next(c for c in saved["comparison"] if c["name"] == saved["selected"]["name"])
    if (chosen["feature_count"], chosen["hidden_units"]) != (len(manifest["compact_sensor_features"]), 16):
        raise ValueError("The selected model changed. Update this script before using it.")
    epochs = int(statistics.median(r["best_epoch"] for r in chosen["runs"]))

    development = rows["train"] + rows["validation"]
    experiments = np.array([int(row["experiment_id"]) for row in development])
    if set(experiments) & set(TEST):
        raise ValueError("A test experiment is in the development data")
    x, y = matrix(development, manifest["compact_sensor_features"]), targets(development)
    score = lambda groups, fit: summary(experiments, y, held_out(experiments, groups, x, y, fit))
    ann = lambda n: (lambda a, b, c: fit_ann(a, b, c, n))
    ann_oof_scores = held_out(experiments, PAIRS, x, y, ann(epochs))
    ann_pair_summary = summary(experiments, y, ann_oof_scores)

    pressure = {int(row["experiment_id"]): float(row["clamp_pressure"]) for row in development}
    report = {
        "epochs": epochs, "epochs_source": "Median best epoch of the selected model's three saved runs",
        "seeds": list(SEEDS), "pairs": PAIRS, "test_experiments_not_predicted": list(TEST),
        "ann_pairs": ann_pair_summary,
        "ann_threshold_analysis": [
            threshold_summary(experiments, y, ann_oof_scores, threshold)
            for threshold in THRESHOLDS
        ],
        "ann_longer_training": {str(n): score(PAIRS, ann(n)) for n in LONGER},
        "logistic_pairs": score(PAIRS, fit_logistic),
        "clamp_pressure_check": pressure_check(experiments, pressure, x, y, epochs),
        "conditions": conditions(rows),
    }
    json_write(results / "ann-validation.json", report)
    with (results / "ann-validation.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["check", "macro_f1", "balanced_accuracy", "worn_recall",
                         "false_worn_alarms", "missed_worn_windows",
                         "experiments_correct", "experiments_checked"])
        for name, r in table_rows(report):
            _, fp, fn, _ = np.asarray(r["confusion_matrix"]).ravel().tolist()
            writer.writerow([name, *(round(r[k], 4) for k in ("macro_f1", "balanced_accuracy", "recall")),
                             fp, fn, r["experiments_correct"], len(r["experiments"])])
        for r in report["ann_threshold_analysis"]:
            writer.writerow([f"ANN threshold {r['threshold']:.2f}", round(r["macro_f1"], 4),
                             round(r["balanced_accuracy"], 4), round(r["recall"], 4),
                             r["false_worn_alarms"], r["missed_worn_windows"],
                             r["experiments_correct"], len(r["experiments"])])
    return report


def table_rows(report):
    return [(f"ANN, left-out pairs, {report['epochs']} epochs", report["ann_pairs"]),
            *((f"ANN, left-out pairs, {n} epochs", r) for n, r in report["ann_longer_training"].items()),
            ("Logistic regression, left-out pairs", report["logistic_pairs"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "Dataset" / "cleaned")
    parser.add_argument("--results", type=Path, default=ROOT / "Results")
    args = parser.parse_args()
    report = run(args.data.resolve(), args.results.resolve())
    print(f"{'Check':42s}{'Macro F1':>9s}{'Recall':>8s}{'Experiments':>13s}")
    for name, r in table_rows(report):
        print(f"{name:42s}{r['macro_f1']:9.3f}{r['recall']:8.3f}{r['experiments_correct']:9d}/{len(r['experiments'])}")
    print("\nANN threshold trade-off on the same left-out-pair predictions")
    print(f"{'Threshold':>9s}{'Macro F1':>10s}{'Bal acc':>9s}{'Precision':>10s}{'Recall':>8s}{'FP':>6s}{'FN':>6s}{'Runs':>8s}")
    for row in report["ann_threshold_analysis"]:
        print(f"{row['threshold']:9.2f}{row['macro_f1']:10.3f}{row['balanced_accuracy']:9.3f}"
              f"{row['precision']:10.3f}{row['recall']:8.3f}{row['false_worn_alarms']:6d}"
              f"{row['missed_worn_windows']:6d}{row['experiments_correct']:5d}/10")
    print("\nClamp pressure, average of five pairs")
    for name, r in report["clamp_pressure_check"].items():
        print(f"  {name:8s}macro F1 {r['macro_f1']:.3f}  recall {r['recall']:.3f}  ", [(p["pair"], round(p["macro_f1"], 2), p["training_experiments"]) for p in r["pairs"]])
    print("\nExperiment  Split       Tool    Feed  Clamp  Spindle power")
    for c in report["conditions"]:
        print(f"{c['experiment_id']:<12d}{c['split']:12s}{c['tool']:8s}{c['feedrate']:<6g}{c['clamp_pressure']:<7g}{c[EXPLAINED[0]]:.4f}")


if __name__ == "__main__":
    main()
