"""Compare inspection advisories on matched held-out passes without training."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import groupby
from math import isfinite
from pathlib import Path

from compare_milling_hold import ROOT, HOLD_SECONDS, key, read_csv, replay

ANN = ROOT / "Results" / "milling_ann_advisory"
CNN = ROOT / "Results" / "milling_cnn_history"
OUTPUT = ROOT / "Results" / "milling_alert_checks"
REFERENCE = 120
RULES = [(115, False), (115, True), (110, False)]


def aligned(ann, cnn):
    if ann is None and cnn is None:
        rows = sorted(read_csv(ROOT / "Milling" / "evaluation" / "passes.csv"), key=key)
        if not rows or len(set(map(key, rows))) != len(rows):
            raise ValueError("Empty or duplicate replay IDs")
        for row in rows:
            row["cnn_um"] = row["five_pass_um"]
            for name in ("contact_s", "wear_um", "ann_um", "cnn_um"):
                row[name] = float(row[name])
                if not isfinite(row[name]):
                    raise ValueError(f"Invalid {name} at {key(row)}")
        return rows
    left = sorted(read_csv(ann / "advisory_replay.csv"), key=key)
    right = sorted(read_csv(cnn / "predictions.csv"), key=key)
    if not left or len(set(map(key, left))) != len(left):
        raise ValueError("Missing or duplicated ANN passes")
    for row, other in zip(left, right, strict=True):
        if key(row) != key(other) or any(float(row[k]) != float(other[k]) for k in ("wear_um", "contact_s")):
            raise ValueError(f"Unmatched pass at {key(row)}")
        row["cnn_um"] = float(other["cnn_um"])
        for name in ("contact_s", "wear_um", "ann_um"):
            row[name] = float(row[name])
        if not all(isfinite(row[k]) for k in ("contact_s", "wear_um", "ann_um", "cnn_um")):
            raise ValueError(f"Invalid reading at {key(row)}")
    return left


def score(rows, model, trigger, latch):
    # Assume no operator intervention before tool replacement for the latch replay.
    replay(rows, model, REFERENCE, trigger=trigger)
    first = crossing = None
    misses = early = starts = high = 0
    active = False
    early_seconds = 0.0
    for i, row in enumerate(rows):
        now = row["contact_s"]
        if row[model + "_raw"]:
            last_high = now
        on = bool(row[model + "_held"]) or (latch and active)
        if on and not active:
            starts += 1
            if first is None:
                first = i
        active = on
        if row["wear_um"] >= REFERENCE:
            high += 1
            if crossing is None:
                crossing = i
            misses += int(not on)
        elif on:
            early += 1
            if i + 1 < len(rows):
                end = rows[i + 1]["contact_s"]
                if not latch:
                    end = min(end, last_high + HOLD_SECONDS)
                early_seconds += end - now
    delay = first - crossing if first is not None and crossing is not None else None
    return dict(machine=key(rows[0])[0], tool=key(rows[0])[1], model=model,
                trigger_um=trigger, hold="until tool change" if latch else f"{HOLD_SECONDS}s",
                delay_passes=delay, misses=misses, early_passes=early, early_seconds=early_seconds,
                alert_starts=starts, high_passes=high, no_warning=first is None)


def main(ann, cnn):
    rows = aligned(ann, cnn)
    results = []
    print(f"{len(rows)} passes. Reference {REFERENCE} um. Positive delay = late.")
    print("Model Trigger Hold  Misses Early Early_seconds Starts Worst_delay High_F1%")
    for model in ("ann", "cnn"):
        for trigger, latch in RULES:
            records = [score(list(group), model, trigger, latch)
                       for _, group in groupby(rows, lambda r: key(r)[:2])]
            results.extend(records)
            misses = sum(r["misses"] for r in records)
            early = sum(r["early_passes"] for r in records)
            seconds = sum(r["early_seconds"] for r in records)
            starts = sum(r["alert_starts"] for r in records)
            hits = sum(r["high_passes"] for r in records) - misses
            worst = max((r["delay_passes"] for r in records if r["delay_passes"] is not None), default=None)
            absent = [r["tool"] for r in records if r["no_warning"]]
            f1 = 200 * hits / (2 * hits + early + misses)
            print(model, trigger, "latch" if latch else "30s", misses, early, seconds, starts, worst, round(f1, 2))
            print("Delays:", {r["tool"]: r["delay_passes"] for r in records}, "No warning:", absent)
    folder = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    with (folder / "per_tool.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path, help="Local advisory export; use with --cnn")
    parser.add_argument("--cnn", type=Path, help="Local five-pass run; use with --ann")
    args = parser.parse_args()
    if (args.ann is None) != (args.cnn is None):
        parser.error("Provide both folders or use the bundled evaluation CSV")
    main(args.ann, args.cnn)
