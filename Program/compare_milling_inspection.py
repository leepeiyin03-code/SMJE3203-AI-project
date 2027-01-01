"""Compare sensors alone, sensors with contact time, and cutting time alone."""
import argparse
import csv
import json
from datetime import datetime, timezone

import numpy as np

from train_milling_ann import FEATURES, ROOT, SETTINGS, TIME, load_passes, predict_ann

# Project inspection rule. See MILLING.md for the evidence and limitations.
INSPECTION_UM = 120.0


def measure(actual, estimates, runs):
    high = actual >= INSPECTION_UM
    alert = estimates >= INSPECTION_UM
    error = estimates - actual
    first_high = int(runs[high].min()) if high.any() else None
    first_alert = int(runs[alert].min()) if alert.any() else None
    delay = None
    if first_high is not None and first_alert is not None:
        delay = first_alert - first_high
    return {
        "mae_um": float(np.abs(error).mean()),
        "high_wear_bias_um": float(error[high].mean()) if high.any() else None,
        "high_passes": int(high.sum()),
        "misses": int((high & ~alert).sum()),
        "false_alarms": int((~high & alert).sum()),
        "first_high_run": first_high,
        "first_alert_run": first_alert,
        "delay_passes": delay,
    }


def compare():
    rows, tools, sensors, time, wear = load_passes()
    runs = np.array([int(row["run"]) for row in rows])
    # Use cumulative cutting time recorded before this pass.
    inputs = {"original": sensors, "contact_time": np.column_stack((sensors, time))}
    features = {"original": FEATURES, "contact_time": [*FEATURES, TIME], "time_only": [TIME]}
    predictions = {name: np.empty_like(wear) for name in features}
    report = {}
    print(f"Candidate: contact_time. Inspection level: {INSPECTION_UM:g} um. Settings: {SETTINGS}")
    print("Tool   Model         MAE (um)   Misses/high   False alarms   Delay (passes)")
    for tool in np.unique(tools):
        held = tools == tool
        train = ~held
        for name, values in inputs.items():
            predictions[name][held] = predict_ann(values[train], wear[train], values[held])
        slope, intercept = np.polyfit(time[train], wear[train], 1)
        predictions["time_only"][held] = slope * time[held] + intercept

        for name, scores in predictions.items():
            if not np.isfinite(scores[held]).all():
                raise ValueError(f"Invalid prediction on tool {tool}")
            result = measure(wear[held], scores[held], runs[held])
            report.setdefault(name, []).append({"tool": int(tool), **result})
            delay = result["delay_passes"]
            timing = f"{delay:+d}" if delay is not None else "N/A"
            missed = f"{result['misses']}/{result['high_passes']}"
            print(f"{tool:4d}   {name:12s} {result['mae_um']:9.2f} {missed:>13} "
                  f"{result['false_alarms']:14d} {timing:>15}", flush=True)

    summary = {}
    for name, records in report.items():
        summary[name] = {
            "equal_tool_mae_um": float(np.mean([r["mae_um"] for r in records])),
            "high_passes": sum(r["high_passes"] for r in records),
            "misses": sum(r["misses"] for r in records),
            "false_alarms": sum(r["false_alarms"] for r in records),
            "tools_without_alert": [r["tool"] for r in records if r["first_alert_run"] is None],
        }
    root = ROOT / "Results" / "milling_contact_time"
    folder = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    metrics = dict(settings=SETTINGS, features=FEATURES, inspection_um=INSPECTION_UM,
                   candidate="contact_time", inputs_by_model=features,
                   high_wear_weight=1.0,
                   summary=summary, per_tool=report,
                   evaluation="Exploratory leave-one-tool-out. Positive delay means late.")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["machine", "tool", "run", "wear_um", *[f"{name}_um" for name in predictions]])
        for i, row in enumerate(rows):
            writer.writerow([row["machine"], tools[i], runs[i], wear[i],
                             *[scores[i] for scores in predictions.values()]])
    print(json.dumps(summary, indent=2))
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Run the paired nine-tool comparison")
    parser.add_argument("--candidate", choices=["contact_time"], default="contact_time",
                        help="Use contact_time for 16 sensors plus cumulative cutting time and a time-only baseline")
    parser.add_argument("--seed", type=int, default=SETTINGS["seed"])
    args = parser.parse_args()
    if args.train:
        SETTINGS["seed"] = args.seed
        compare()
    else:
        parser.print_help()
