"""Replay the 16- and 17-input milling ANNs from saved estimates without training."""
import argparse
import csv
import json
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import numpy as np

from compare_milling_hold import HOLD_SECONDS, key, replay
from ensemble_milling_ann import INSPECTION_UM, SEEDS, aligned_scores, find_runs
from train_milling_ann import FEATURES, ROOT, TIME, load_passes

OUTPUT = ROOT / "Results" / "milling_accuracy"
MODELS = {"sensors_16": "original_um", "with_time_17": "contact_time_um"}


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def measure(passes, model):
    """Use held dashboard decisions for classification and continuous estimates for wear error."""
    actual = np.array([float(row["wear_um"]) for row in passes])
    estimates = np.array([float(row[model + "_um"]) for row in passes])
    high = actual >= INSPECTION_UM
    alert = np.array([bool(row[model + "_held"]) for row in passes])
    tp = int((high & alert).sum())
    fp = int((~high & alert).sum())
    fn = int((high & ~alert).sum())
    tn = int((~high & ~alert).sum())
    recall = percentage(tp, tp + fn)
    specificity = percentage(tn, tn + fp)
    errors = estimates - actual
    return dict(model=model, passes=len(passes), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy_pct=percentage(tp + tn, len(passes)), precision_pct=percentage(tp, tp + fp),
                recall_pct=recall, specificity_pct=specificity, false_positive_rate_pct=percentage(fp, tn + fp),
                balanced_accuracy_pct=(recall + specificity) / 2 if None not in (recall, specificity) else None,
                high_wear_f1_pct=percentage(2 * tp, 2 * tp + fp + fn),
                mae_um=float(np.abs(errors).mean()), rmse_um=float(np.sqrt(np.mean(errors ** 2))))


def tool_metrics(passes, model):
    replay(passes, model, INSPECTION_UM)
    active = [bool(r[model + "_held"]) for r in passes]
    high = [float(r["wear_um"]) >= INSPECTION_UM for r in passes]
    crossing = next((key(r)[2] for r, h in zip(passes, high) if h), None)
    first = next((key(r)[2] for r, on in zip(passes, active) if on), None)
    starts = [i for i, on in enumerate(active) if on and (i == 0 or not active[i - 1])]
    delay = first - crossing if first is not None and crossing is not None else None
    return dict(machine=key(passes[0])[0], tool=key(passes[0])[1], **measure(passes, model),
                crossing_run=crossing, first_alert_run=first, delay_passes=delay,
                early_alert_episodes=sum(not high[i] for i in starts))


def compare(selected=None):
    folders, settings = find_runs(selected)
    prepared, _, _, _, _ = load_passes()
    prepared.sort(key=key)
    keys = [key(r) for r in prepared]
    actual = np.array([float(r["wear"]) for r in prepared])
    passes = [dict(machine=k[0], tool=k[1], run=k[2], contact_s=float(r[TIME]), wear_um=y)
              for k, r, y in zip(keys, prepared, actual, strict=True)]
    for folder in folders.values():
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if report["inputs_by_model"]["original"] != FEATURES:
            raise ValueError(f"Unexpected original ANN features in {folder}")
    for name, column in MODELS.items():
        scores = [aligned_scores(folders[s], keys, actual, column=column) for s in SEEDS]
        for row, score in zip(passes, np.mean(scores, axis=0), strict=True):
            row[name + "_um"] = float(score)

    records = []
    for _, group in groupby(passes, key=lambda row: key(row)[:2]):
        group_rows = list(group)
        for name in MODELS:
            records.append(tool_metrics(group_rows, name))
    totals = {}
    print("ANN settings:", settings)
    print(f"{len(passes)} passes, seeds {SEEDS}, inspection {INSPECTION_UM:g} um, hold {HOLD_SECONDS} cutting s")
    for name in MODELS:
        group = [r for r in records if r["model"] == name]
        result = measure(passes, name)
        result["equal_tool_mae_um"] = float(np.mean([r["mae_um"] for r in group]))
        result["early_alert_episodes"] = sum(r["early_alert_episodes"] for r in group)
        totals[name] = result
    print("Model          Accuracy  Precision  Recall  Specificity  F1 (high)   FP   FN   Tool MAE (um)")
    for name, result in totals.items():
        print(f"{name:14s} {result['accuracy_pct']:7.2f}% {result['precision_pct']:9.2f}% "
              f"{result['recall_pct']:6.2f}% {result['specificity_pct']:10.2f}% "
              f"{result['high_wear_f1_pct']:9.2f}% {result['fp']:4d} {result['fn']:4d} "
              f"{result['equal_tool_mae_um']:12.2f}")
    print("Tool    False-alarm passes     Misses    First delay (+ means late), 16 -> 17")
    for a, b in zip(records[::2], records[1::2], strict=True):
        def pair(k):
            return f"{a[k]} -> {b[k]}"
        print(f"{a['tool']:4} {pair('fp'):>21} {pair('fn'):>11} {pair('delay_passes'):>18}")
    folder = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    metrics = dict(settings=settings, seeds=SEEDS, inspection_um=INSPECTION_UM, hold_seconds=HOLD_SECONDS,
                   sources={s: f.name for s, f in folders.items()}, summary=totals, per_tool=records,
                   evaluation="Leave-one-tool-out development predictions, mean of three seeds per pass. "
                              "Counts use held alerts; positive delay means late. Only equal_tool_mae_um "
                              "weights tools equally. Other summary metrics pool passes.")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    for file, data in (("summary.csv", list(totals.values())), ("per_tool.csv", records), ("alerts.csv", passes)):
        with (folder / file).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Evaluate existing predictions")
    parser.add_argument("--runs", type=Path, nargs=3, help="Contact-time folders for seeds 7, 21 and 42")
    args = parser.parse_args()
    if args.run:
        compare(args.runs)
    else:
        parser.print_help()
