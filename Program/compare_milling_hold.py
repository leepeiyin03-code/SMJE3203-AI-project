"""Replay the 120 um warning with and without a hold using saved window predictions."""
import argparse
import csv
import json
from datetime import datetime, timezone
from itertools import groupby
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASSES = ROOT / "Dataset" / "milling_prepared" / "full" / "passes.csv"
SOURCE = ROOT / "Results" / "milling_window"
OUTPUT = ROOT / "Results" / "milling_hold"
HOLD_SECONDS = 30
MODELS = ("original", "rolling")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return int(row["machine"]), int(row["tool"]), int(row["run"])


def load_saved(folder):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    prepared = read_csv(PASSES)
    index = {key(r): r for r in prepared}
    rows = sorted(read_csv(folder / "predictions.csv"), key=key)
    expected = {k for k in index if k[2] >= report["window_passes"]}
    if (len(index) != len(prepared) or len(rows) != report["scored_passes"]
            or len(rows) != len(expected) or set(map(key, rows)) != expected):
        raise ValueError("Saved predictions and prepared pass IDs disagree.")
    for row in rows:
        source = index[key(row)]
        if float(row["wear_um"]) != float(source["wear"]):
            raise ValueError(f"Wear label mismatch at {key(row)}")
        row["contact_s"] = float(source["cumulated_tool_contact_time"])
        if not all(isfinite(float(row[k])) for k in ("contact_s", "wear_um", "original_um", "rolling_um")):
            raise ValueError(f"Invalid reading at {key(row)}")
    return report, rows


def replay(rows, model, threshold, *, trigger=None):
    """One tool at a time. Count the elapsed cutting time since the latest high estimate."""
    if trigger is None:
        trigger = threshold
    last_high = None
    previous = None
    counts = {"high_passes": 0, "misses": 0, "false_alarms": 0, "recovered": 0, "extra_false": 0}
    for row in rows:
        now = row["contact_s"]
        if previous is not None and now <= previous:
            raise ValueError(f"Contact time must increase at {key(row)}")
        previous = now
        raw = float(row[model + "_um"]) >= trigger
        if raw:
            last_high = now
        held = last_high is not None and now - last_high < HOLD_SECONDS
        row[model + "_raw"] = int(raw)
        row[model + "_held"] = int(held)
        # Recorded wear is used only for evaluation.
        high = float(row["wear_um"]) >= threshold
        counts["high_passes"] += int(high)
        counts["misses"] += int(high and not held)
        counts["false_alarms"] += int(not high and held)
        counts["recovered"] += int(high and held and not raw)
        counts["extra_false"] += int(not high and held and not raw)
    return counts


def compare(folder):
    report, rows = load_saved(folder)
    threshold = report["inspection_um"]
    if threshold != 120 or HOLD_SECONDS <= 0:
        raise ValueError("Expected a 120 um inspection threshold and a positive hold duration.")
    per_tool = []
    for (machine, tool), group in groupby(rows, key=lambda r: key(r)[:2]):
        passes = list(group)
        for model in MODELS:
            per_tool.append(dict(machine=machine, tool=tool, model=model, **replay(passes, model, threshold)))
    summary = {}
    print(f"{len(rows)} scored passes. Inspect at {threshold:g} um. Hold: {HOLD_SECONDS} cutting seconds.")
    print("Model      Misses (raw -> held)   False alarms (raw -> held)   Recovered   Extra false")
    for model in MODELS:
        records = [r for r in per_tool if r["model"] == model]
        totals = {k: sum(r[k] for r in records) for k in ("high_passes", "misses", "false_alarms",
                                                          "recovered", "extra_false")}
        original = report["summary"][model]
        if (totals["misses"] + totals["recovered"] != original["misses"]
                or totals["false_alarms"] - totals["extra_false"] != original["false_alarms"]
                or totals["high_passes"] != original["high_passes"]):
            raise ValueError(f"Replay disagrees with saved {model} metrics.")
        summary[model] = dict(raw_misses=original["misses"], raw_false_alarms=original["false_alarms"], **totals)
        print(f"{model:10} {original['misses']:6} -> {totals['misses']:<12} "
              f"{original['false_alarms']:10} -> {totals['false_alarms']:<10} "
              f"{totals['recovered']:9} {totals['extra_false']:13}")
        for r in records:
            if r["recovered"] or r["extra_false"]:
                print(f"  Tool {r['tool']}: {r['recovered']} recovered, {r['extra_false']} extra false-alarm passes")
    output = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    result = dict(source=folder.name, inspection_um=threshold, hold_seconds=HOLD_SECONDS,
                  scored_passes=len(rows), summary=summary, per_tool=per_tool,
                  rule="At each scored pass use the last estimate at or above threshold within "
                       "(contact_s - hold_seconds, contact_s]. Reset per tool. Contact time is "
                       "recorded at pass start. Counts are per pass, not independent events.")
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "alerts.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["machine", "tool", "run", "contact_s", "wear_um"]
        fields.extend(name + suffix for name in MODELS for suffix in ("_um", "_raw", "_held"))
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Replay saved predictions without retraining")
    parser.add_argument("--results", type=Path, help="Window comparison directory (default: latest complete run)")
    args = parser.parse_args()
    if args.run:
        if args.results is None:
            folders = sorted(p.parent for p in SOURCE.glob("*/metrics.json") if (p.parent / "predictions.csv").is_file())
            if not folders:
                parser.error("No saved milling_window comparison found.")
            args.results = folders[-1]
        compare(args.results)
    else:
        parser.print_help()
