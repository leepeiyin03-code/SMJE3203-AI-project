"""Compare held-out milling CNNs with the same warning rules."""
import argparse
import csv
import json
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import numpy as np

import train_milling_cnn as cnn
from compare_milling_hold import key, replay
from save_milling_cnn import ADVISORY_UM

OUTPUT = cnn.ROOT / "Results" / "milling_cnn_no_time"
HISTORY_OUTPUT = cnn.ROOT / "Results" / "milling_cnn_history"
WEIGHTED_OUTPUT = cnn.ROOT / "Results" / "milling_cnn_weighted"


def check_source(folder, *, weighted=False):
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    if recipe.get("history_length", 1) != (5 if weighted else 1) or "underestimate_penalty" in recipe:
        raise ValueError("Use the original unweighted five-pass run for --weighted, single-pass otherwise")
    ann = cnn.ANN_RESULTS / recipe["ann_source"]
    expected = dict(settings=cnn.SETTINGS, seeds=list(cnn.SEEDS), time_input=cnn.TIME,
                    signals=json.loads(json.dumps(cnn.schema())), hold_seconds=cnn.HOLD_SECONDS,
                    inspection_um=cnn.INSPECTION_UM, cache_hash=cnn.digest(cnn.CACHE),
                    data_hash=cnn.digest(cnn.DATA / "passes.csv"),
                    baseline_hash=cnn.digest(ann / "alerts.csv"))
    for field, value in expected.items():
        if recipe[field] != value:
            raise ValueError(f"Reference mismatch: {field}")
    return ann


def read_predictions(folder):
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=key)
    if not rows or len(set(map(key, rows))) != len(rows):
        raise ValueError("Empty or duplicate pass IDs")
    return rows


def compare(source, folder, history_length=1, *, weighted=False):
    history = history_length > 1
    variant = "five_pass" if history else "no_time"
    labels = (("cnn", "1"), (variant, str(history_length))) if history else (("cnn", "yes"), (variant, "no"))
    if weighted:
        variant = "weighted"
        labels = (("cnn", "base"), (variant, "1.5x"))
    rows = read_predictions(source)
    candidate = read_predictions(folder)
    for row, other in zip(rows, candidate, strict=True):
        if key(row) != key(other) or any(float(row[k]) != float(other[k]) for k in ("wear_um", "contact_s")):
            raise ValueError(f"Pass mismatch at {key(row)}")
        row["contact_s"] = float(row["contact_s"])
        row[variant + "_um"] = float(other["cnn_um"])
    results = []
    print(f"Matched comparison: {ADVISORY_UM} um warning, {cnn.INSPECTION_UM} um reference, "
          f"{cnn.HOLD_SECONDS} s hold. Positive delay = late. Negative bias = underestimate.")
    column = "Loss" if weighted else ("Passes" if history else "Clock")
    band = "110-130" if weighted else "110-<130"
    print(f"Tool  {column:6}    Delay   Misses   Early passes   Bias {band} um   MAE (um)")
    for (_, tool), group in groupby(rows, key=lambda row: key(row)[:2]):
        passes = list(group)
        wear = np.array([float(r["wear_um"]) for r in passes])
        near = (wear >= 110) & (wear <= 130 if weighted else wear < 130)
        high = np.flatnonzero(wear >= cnn.INSPECTION_UM)
        for model, label in labels:
            replay(passes, model, cnn.INSPECTION_UM, trigger=ADVISORY_UM)
            metrics = cnn.measure(passes, model)
            first = next((i for i, r in enumerate(passes) if r[model + "_held"]), None)
            delay = int(first - high[0]) if first is not None and high.size else None
            error = np.array([float(r[model + "_um"]) for r in passes]) - wear
            bias = float(error[near].mean()) if near.any() else None
            results.append(dict(tool=tool, clock="yes" if history else label,
                                history_length=history_length if weighted else (int(label) if history else 1),
                                delay_passes=delay, near_passes=int(near.sum()),
                                bias_um=bias, **metrics))
            bias_text = f"{bias:+.2f}" if bias is not None else "N/A"
            print(f"{tool:4}  {label:6} {str(delay):>8} {metrics['fn']:8} {metrics['fp']:14} "
                  f"{bias_text:>18} {metrics['mae_um']:10.2f}")
    totals = {}
    for model, _ in labels:
        metrics = cnn.measure(rows, model)
        metrics["equal_tool_mae_um"] = float(np.mean([r["mae_um"] for r in results if r["model"] == model]))
        totals[model] = metrics
        if weighted:
            high_tools = [r for r in results if r["model"] == model and r["tp"] + r["fn"] > 0]
            delays = [r["delay_passes"] for r in high_tools if r["delay_passes"] is not None]
            metrics["tools_without_warning"] = [r["tool"] for r in high_tools if r["delay_passes"] is None]
            metrics["worst_delay_passes"] = max(delays, default=None)
            print(model, "worst first-warning delay:", metrics["worst_delay_passes"],
                  "tools without warning:", metrics["tools_without_warning"])
        print(model, "equal-tool MAE (um), missed passes, early passes, recall (%), high F1 (%):",
              *(round(metrics[k], 3) for k in ("equal_tool_mae_um", "fn", "fp", "recall_pct", "high_wear_f1_pct")))
    report = dict(reference=source.name, advisory_um=ADVISORY_UM, inspection_um=cnn.INSPECTION_UM,
                  hold_seconds=cnn.HOLD_SECONDS, totals=totals, per_tool=results)
    path = folder / ("history_comparison.json" if history else "time_comparison.json")
    if weighted:
        path = folder / "weighted_comparison.json"
        report["underestimate_penalty"] = cnn.UNDER_ESTIMATE
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Comparison:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Saved reference run directory")
    action = parser.add_mutually_exclusive_group(required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--five-pass", action="store_true", help="Compare five passes with one pass")
    mode.add_argument("--weighted", action="store_true", help="Compare two five-pass CNNs with and without the 1.5x penalty")
    action.add_argument("--train", action="store_true", help="Fit the candidate and compare with saved estimates")
    action.add_argument("--check", action="store_true", help="Check data and saved reference only")
    action.add_argument("--resume", type=Path, help="Continue a run with the same options")
    args = parser.parse_args()
    source = args.reference
    if source is None:
        root = HISTORY_OUTPUT if args.weighted else cnn.OUTPUT
        available = sorted(p.parent for p in root.glob("*/predictions.csv") if (p.parent / "recipe.json").exists())
        if not available:
            parser.error("Provide --reference with the original CNN run")
        source = available[-1]
    ann = check_source(source, weighted=args.weighted)
    saved = read_predictions(source)
    prepared = cnn.load_passes()[0]
    if list(map(key, saved)) != sorted(map(key, prepared)):
        raise ValueError("Pass IDs differ from prepared dataset")
    length = 5 if args.five_pass or args.weighted else 1
    output = WEIGHTED_OUTPUT if args.weighted else (HISTORY_OUTPUT if args.five_pass else OUTPUT)
    if length == 5:
        windows = cnn.pass_history(prepared, length)
        print("Full five-pass histories:", int(np.sum(windows[:, 0] != windows[:, 1])))
    print(f"Reference: {source.name}, {len(saved)} passes. Candidate: {length} pass(es), "
          f"cutting time enabled: {length == 5}, weighted: {args.weighted}", flush=True)
    if not args.check:
        folder = args.resume or output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        cnn.train(folder, ann, without_time=length == 1, history_length=length, weighted=args.weighted)
        compare(source, folder, length, weighted=args.weighted)
