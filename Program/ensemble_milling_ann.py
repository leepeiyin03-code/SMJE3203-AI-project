"""Average three saved contact-time ANN estimates per pass, without retraining."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from compare_milling_inspection import INSPECTION_UM, measure
from train_milling_ann import FEATURES, ROOT, SETTINGS, TIME, load_passes, predict_ann, read_rows

SEEDS = (7, 21, 42)
SOURCE = ROOT / "Results" / "milling_contact_time"
OUTPUT = ROOT / "Results" / "milling_ensemble"


def pass_key(row):
    return int(row["machine"]), int(row["tool"]), int(row["run"])


def find_runs(selected=None):
    """Require an unambiguous set of runs rather than silently selecting a rerun."""
    folders = {}
    settings = None
    paths = [folder / "metrics.json" for folder in selected] if selected else sorted(SOURCE.glob("*/metrics.json"))
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        config = report["settings"].copy()
        seed = config.pop("seed")
        if seed not in SEEDS or report.get("candidate") != "contact_time":
            continue
        if seed in folders:
            raise ValueError(f"Multiple runs for seed {seed}. Specify the three folders with --runs.")
        if (report["inspection_um"] != INSPECTION_UM or report["high_wear_weight"] != 1
                or report["inputs_by_model"]["contact_time"] != [*FEATURES, TIME]):
            raise ValueError(f"Unexpected threshold, weight or inputs in {path}")
        if settings is not None and settings != config:
            raise ValueError(f"Training settings differ in {path}")
        settings = config
        folders[seed] = path.parent
    if set(folders) != set(SEEDS):
        raise ValueError(f"Need seeds {SEEDS}, found {sorted(folders)}")
    return folders, settings


def aligned_scores(folder, keys, wear, *, column="contact_time_um"):
    saved = read_rows(folder / "predictions.csv")
    index = {pass_key(row): row for row in saved}
    if len(index) != len(saved) or set(index) != set(keys):
        raise ValueError(f"Duplicate, missing or extra predictions in {folder}")
    actual = np.array([float(index[k]["wear_um"]) for k in keys])
    scores = np.array([float(index[k][column]) for k in keys])
    if not np.array_equal(actual, wear) or not np.isfinite(scores).all():
        raise ValueError(f"Wear labels disagree or predictions are invalid in {folder}")
    return scores


def evaluate(tools, runs, wear, scores):
    records = []
    for tool in np.unique(tools):
        held = tools == tool
        result = measure(wear[held], scores[held], runs[held])
        first = result["first_high_run"]
        crossing = held & (runs == first) if first is not None else None
        result["estimate_at_crossing_um"] = float(scores[crossing].item()) if first is not None else None
        high = held & (wear >= INSPECTION_UM)
        detected = high & (scores >= INSPECTION_UM)
        first_hit = int(runs[detected].min()) if detected.any() else None
        initial = int((high & (runs < first_hit)).sum()) if first_hit is not None else int(high.sum())
        result["first_high_alert_run"] = first_hit
        result["initial_misses"] = initial
        result["later_misses"] = result["misses"] - initial
        records.append(dict(tool=int(tool), **result))
    summary = {
        "equal_tool_mae_um": float(np.mean([r["mae_um"] for r in records])),
        "high_passes": sum(r["high_passes"] for r in records),
        "misses": sum(r["misses"] for r in records),
        "initial_misses": sum(r["initial_misses"] for r in records),
        "later_misses": sum(r["later_misses"] for r in records),
        "false_alarms": sum(r["false_alarms"] for r in records),
        "tools_without_alert": [r["tool"] for r in records if r["first_alert_run"] is None],
    }
    return records, summary


def held_out_predictions(inputs, tools, wear):
    scores = {name: np.full((len(SEEDS), len(tools)), np.nan) for name in inputs}
    previous_seed = SETTINGS["seed"]
    try:
        for tool in np.unique(tools):
            held = tools == tool
            train = ~held
            for i, seed in enumerate(SEEDS):
                SETTINGS["seed"] = seed
                for name, values in inputs.items():
                    # predict_ann fits a new scaler on just the eight training tools.
                    scores[name][i, held] = predict_ann(values[train], wear[train], values[held])
            print(f"Held out tool {tool}: {held.sum()} passes scored by both models.", flush=True)
    finally:
        SETTINGS["seed"] = previous_seed
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Missing or invalid wear predictions.")
    return scores


def compare_ensembles(rows, scored, tools, runs, wear, inputs, feature_names, output,
                      **details):
    """Train a pair of ensembles and save aligned predictions on the scored rows."""
    original, candidate = inputs
    for name, values in inputs.items():
        if values.shape != (len(wear), len(feature_names[name])) or not np.isfinite(values).all():
            raise ValueError(f"Invalid feature matrix for {name}")
    scores = held_out_predictions(inputs, tools, wear)
    summary, per_tool, columns = {}, {}, {}
    for name, values in scores.items():
        for seed, estimates in zip(SEEDS, values, strict=True):
            columns[f"{name}_seed_{seed}"] = estimates
        # Average wear in micrometres before applying the inspection threshold.
        columns[name] = values.mean(axis=0)
    for name, estimates in columns.items():
        per_tool[name], summary[name] = evaluate(tools, runs, wear, estimates)

    print("Model           Mean MAE (um)   Misses/high   False alarms")
    for name in inputs:
        r = summary[name]
        misses = f"{r['misses']}/{r['high_passes']}"
        print(f"{name:14s} {r['equal_tool_mae_um']:13.2f} {misses:>13} {r['false_alarms']:14d}")
    print("Tool   Delay (passes)   Misses   False alarms   Estimate at crossing (um)")
    print(f"       {original} -> {candidate} for each column. Positive delay means late.")
    for left, right in zip(per_tool[original], per_tool[candidate], strict=True):
        def pair(key, spec):
            values = [format(r[key], spec) if r[key] is not None else "N/A" for r in (left, right)]
            return " -> ".join(values)

        print(f"{left['tool']:4d} {pair('delay_passes', '+d'):>16} {pair('misses', 'd'):>11} "
              f"{pair('false_alarms', 'd'):>14} {pair('estimate_at_crossing_um', '.2f'):>23}")
    folder = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    report = dict(settings={**SETTINGS, "seed": list(SEEDS)}, inspection_um=INSPECTION_UM,
                  scored_passes=int(scored.sum()), inputs=feature_names,
                  evaluation="Leave one tool out. Positive delay is late.",
                  summary=summary, per_tool=per_tool, **details)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["machine", "tool", "run", "wear_um", *[f"{key}_um" for key in columns]])
        for i, source in enumerate(np.flatnonzero(scored)):
            writer.writerow([rows[source]["machine"], tools[i], runs[i], wear[i],
                             *[estimates[i] for estimates in columns.values()]])
    print("Saved:", folder)
    return report


def main(selected=None):
    folders, settings = find_runs(selected)
    rows, tools, _, _, wear = load_passes()
    keys = [pass_key(row) for row in rows]
    runs = np.array([key[2] for key in keys])
    predictions = {f"seed_{seed}": aligned_scores(folders[seed], keys, wear) for seed in SEEDS}
    # Average continuous estimates first. Apply the inspection rule once per pass.
    predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)
    per_tool, summary = {}, {}
    for name, scores in predictions.items():
        per_tool[name], summary[name] = evaluate(tools, runs, wear, scores)
    print("Model       Mean MAE (um)   Misses/high   False alarms")
    for name, r in summary.items():
        missed = f"{r['misses']}/{r['high_passes']}"
        print(f"{name:10} {r['equal_tool_mae_um']:13.2f} {missed:>13} {r['false_alarms']:14d}")
    print("Tool   First high   First alert   Delay   ANN at crossing (um)   Misses   False alarms")
    for r in per_tool["ensemble"]:
        delay = r["delay_passes"]
        timing = f"{delay:+d}" if delay is not None else "N/A"
        estimate = r["estimate_at_crossing_um"]
        value = f"{estimate:.2f}" if estimate is not None else "N/A"
        print(f"{r['tool']:4} {str(r['first_high_run']):>12} {str(r['first_alert_run']):>13} "
              f"{timing:>7} {value:>22} {r['misses']:8} {r['false_alarms']:14}")
    output = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    report = dict(settings=settings, inspection_um=INSPECTION_UM, summary=summary, per_tool=per_tool,
                  sources={str(seed): folder.name for seed, folder in folders.items()},
                  method="Equal mean of held-out contact-time ANN estimates, then threshold each pass.")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["machine", "tool", "run", "wear_um", *[f"{name}_um" for name in predictions],
                         "actual_high", "inspect"])
        for i, key in enumerate(keys):
            writer.writerow([*key, wear[i], *[values[i] for values in predictions.values()],
                             int(wear[i] >= INSPECTION_UM), int(predictions["ensemble"][i] >= INSPECTION_UM)])
    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Compare saved predictions only")
    parser.add_argument("--runs", type=Path, nargs=3, help="Three explicit run folders if seeds were repeated")
    args = parser.parse_args()
    if args.run:
        main(args.runs)
    else:
        parser.print_help()
