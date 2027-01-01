"""Compare 120 and 115 um dashboard triggers using saved original ANN estimates."""
import argparse
import csv
import json
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

from compare_milling_hold import HOLD_SECONDS, ROOT, SOURCE, key, load_saved, replay

INSPECTION_UM = 120
EARLY_UM = 115
OUTPUT = ROOT / "Results" / "milling_triggers"


def compare(folder):
    report, rows = load_saved(folder)
    if report["inspection_um"] != INSPECTION_UM or HOLD_SECONDS != 30:
        raise ValueError("Expected a 120 um recorded inspection level and 30 s hold.")
    records = []
    for (machine, tool), group in groupby(rows, key=lambda r: key(r)[:2]):
        passes = list(group)
        high = [r for r in passes if float(r["wear_um"]) >= INSPECTION_UM]
        if not high:
            raise ValueError(f"No recorded inspection crossing for tool {tool}")
        crossing = key(high[0])[2]
        for trigger in (INSPECTION_UM, EARLY_UM):
            counts = replay(passes, "original", INSPECTION_UM, trigger=trigger)
            field = f"alert_{trigger}"
            for row in passes:
                row[field] = row["original_held"]
            first = next((key(r)[2] for r in passes if r[field]), None)
            first_hit = next((key(r)[2] for r in high if r[field]), None)
            later = sum(not r[field] for r in high if first_hit is not None and key(r)[2] > first_hit)
            records.append(dict(machine=machine, tool=tool, trigger_um=trigger, crossing_run=crossing,
                                first_alert_run=first, delay_passes=None if first is None else first - crossing,
                                first_correct_high_run=first_hit, later_misses=later, **counts))

    summary = {}
    print(f"{len(rows)} passes. Recorded high wear >= {INSPECTION_UM} um. Hold: {HOLD_SECONDS} cutting seconds.")
    print("Trigger   Misses/high   False-alarm passes   Later misses")
    for trigger in (INSPECTION_UM, EARLY_UM):
        subset = [r for r in records if r["trigger_um"] == trigger]
        totals = {k: sum(r[k] for r in subset) for k in ("misses", "high_passes", "false_alarms", "later_misses")}
        summary[str(trigger)] = totals
        missed = f"{totals['misses']}/{totals['high_passes']}"
        print(f"{trigger:7} {missed:>13} {totals['false_alarms']:20} {totals['later_misses']:14}")
    print("Tool   Delay (passes)    Misses    False-alarm passes   Earlier by")
    print("       120 -> 115 um. Positive delay means late.")
    for base, early in zip(records[::2], records[1::2], strict=True):
        def pair(k):
            return " -> ".join("N/A" if r[k] is None else str(r[k]) for r in (base, early))

        advance = "N/A"
        if base["first_alert_run"] is not None and early["first_alert_run"] is not None:
            advance = base["first_alert_run"] - early["first_alert_run"]
        print(f"{base['tool']:4d} {pair('delay_passes'):>16} {pair('misses'):>10} "
              f"{pair('false_alarms'):>21} {advance:>12}")

    output = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    metrics = dict(source=folder.name, model="original", inspection_um=INSPECTION_UM,
                   hold_seconds=HOLD_SECONDS, scored_passes=len(rows), summary=summary, per_tool=records,
                   rule="Alert if any estimate in the same tool's last 30 cutting seconds "
                        "(open left, closed right) reaches the trigger. Pass-start timestamps. "
                        "Recorded wear >= 120 um defines high wear for both rules.")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "alerts.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["machine", "tool", "run", "contact_s", "wear_um", "original_um",
                  f"alert_{INSPECTION_UM}", f"alert_{EARLY_UM}"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Replay saved predictions without training")
    parser.add_argument("--results", type=Path, help="Window comparison folder (defaults to latest complete run)")
    args = parser.parse_args()
    if args.run:
        if args.results is None:
            folders = sorted(p.parent for p in SOURCE.glob("*/metrics.json") if (p.parent / "predictions.csv").is_file())
            if not folders:
                parser.error("No saved milling_window results found.")
            args.results = folders[-1]
        compare(args.results)
    else:
        parser.print_help()
