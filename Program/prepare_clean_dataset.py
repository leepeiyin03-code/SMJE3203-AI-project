"""Clean CNC readings and extract non-overlapping cutting-window features.

Python standard library only. See README.md beside this script.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVALUATION = {11: "validation", 13: "validation", 9: "validation",
              17: "test", 18: "test", 10: "test"}
STAGE = re.compile(r"Layer\s+(\d+)\s+(Up|Down)", re.IGNORECASE)
AXES = ("X1", "Y1", "Z1", "S1")
SIGNALS = [f"{axis}_{name}" for axis in AXES for name in
           ("CurrentFeedback", "OutputCurrent", "ActualVelocity", "ActualAcceleration")]
SIGNALS += [f"{axis}_OutputPower" for axis in ("X1", "Y1", "S1")]
ERRORS = [f"{axis}_{name}Error" for axis in AXES
          for name in ("Position", "Velocity", "Acceleration")]
STATS = ("mean", "std", "rms", "ptp")
# The spindle cuts at about 53. Below this it is stopped or still speeding up.
MIN_SPINDLE_VELOCITY = 40
FEATURES = [f"{signal}__{stat}" for signal in SIGNALS + ERRORS for stat in STATS]
# Cutting-load signals only: a smaller candidate set for a dataset with 14 runs.
COMPACT_SIGNALS = [f"{axis}_{name}" for axis in ("X1", "Y1", "S1")
                   for name in ("CurrentFeedback", "OutputCurrent", "OutputPower")]
CONTEXT = ["feedrate", "clamp_pressure", "machining_process"]
META = ["experiment_id", "split", "tool_condition", "tool_worn", "feedrate",
        "clamp_pressure", "machining_process"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"Missing or duplicate columns: {path}")
        rows = list(reader)
    return header, rows


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_values(row, columns):
    # A malformed row is rejected rather than repaired by shifting columns.
    if None in row or any(value is None for value in row.values()):
        raise ValueError("Malformed CSV row")
    values = {name: float(row[name]) for name in columns}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Non-finite measurement")
    return values


def derived_signals(values):
    result = {name: values[name] for name in SIGNALS}
    for axis in AXES:
        for name in ("Position", "Velocity", "Acceleration"):
            result[f"{axis}_{name}Error"] = (
                values[f"{axis}_Command{name}"] - values[f"{axis}_Actual{name}"])
    return result


def window_features(window):
    result = {}
    for signal in SIGNALS + ERRORS:
        values = [row[signal] for row in window]
        stats = (statistics.fmean(values), statistics.pstdev(values),
                 math.sqrt(statistics.fmean(value * value for value in values)),
                 max(values) - min(values))
        if not all(math.isfinite(value) for value in stats):
            raise ValueError(f"Non-finite window statistic: {signal}")
        result.update({f"{signal}__{stat}": value for stat, value in zip(STATS, stats)})
    return result


def build(dataset, output, window_samples=20, include_incomplete=False):
    if window_samples < 2:
        raise ValueError("window_samples must be at least 2")
    dataset, output = dataset.resolve(), output.resolve()
    if output == dataset or dataset.is_relative_to(output):
        raise ValueError("Output must not replace the raw dataset directory")
    _, labels = read_csv(dataset / "train.csv")
    ids = [int(label["No"]) for label in labels]
    if len(ids) != len(set(ids)) or set(ids) != set(range(1, 19)):
        raise ValueError("Expected unique labels for experiments 1 through 18")
    clean, windows, audit, hashes = [], [], [], {}
    numeric_columns = None
    for label in labels:
        experiment_id = int(label["No"])
        condition = label["tool_condition"].strip().lower()
        if condition not in ("unworn", "worn"):
            raise ValueError(f"Unknown condition for experiment {experiment_id}")
        completed = label["machining_finalized"].strip().lower()
        if completed not in ("yes", "no"):
            raise ValueError(f"Invalid completion label: {experiment_id}")
        included = include_incomplete or completed == "yes"
        path = dataset / f"experiment_{experiment_id:02d}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        header, rows = read_csv(path)
        columns = [name for name in header if name != "Machining_Process"]
        if numeric_columns is None:
            numeric_columns = columns
        if columns != numeric_columns or "Machining_Process" not in header:
            raise ValueError(f"Inconsistent source schema: {path}")
        required = set(SIGNALS + [f"{a}_{kind}{n}" for a in AXES
                        for kind in ("Command", "Actual")
                        for n in ("Position", "Velocity", "Acceleration")])
        required.update(("M1_CURRENT_FEEDRATE", "M1_CURRENT_PROGRAM_NUMBER"))
        if not required.issubset(columns):
            raise ValueError(f"Missing sensor columns: {path}")
        base = dict(experiment_id=experiment_id,
                    split=EVALUATION.get(experiment_id, "train"),
                    tool_condition=condition, tool_worn=int(condition == "worn"),
                    feedrate=float(label["feedrate"]),
                    clamp_pressure=float(label["clamp_pressure"]))
        if not all(math.isfinite(base[k]) and base[k] > 0 for k in ("feedrate", "clamp_pressure")):
            raise ValueError(f"Invalid operating conditions: {experiment_id}")
        counts = Counter()
        pending = []
        previous_index, previous_stage = -2, None
        start_clean, start_windows = len(clean), len(windows)

        def flush():
            counts["short_segment_tail_rows"] += len(pending)
            pending.clear()

        for index, row in enumerate(rows):
            if not included:
                counts["excluded_incomplete_rows"] += 1
                continue
            match = STAGE.fullmatch((row.get("Machining_Process") or "").strip())
            if not match or int(match[1]) not in (1, 2, 3):
                counts["non_cutting_rows"] += 1
                flush()
                continue
            counts["cutting_rows_before_quality_filter"] += 1
            stage = f"Layer {int(match[1])} {match[2].capitalize()}"
            try:
                values = numeric_values(row, columns)
            except (ValueError, TypeError):
                counts["invalid_numeric_rows"] += 1
                flush()
                continue
            # The first two rules come from the source README.txt; the spindle rule is ours.
            flags = []
            if values["M1_CURRENT_FEEDRATE"] == 50:
                flags.append("flag_feedrate_50")
            if values["X1_ActualPosition"] == 198:
                flags.append("flag_x_position_198")
            if values["S1_ActualVelocity"] < MIN_SPINDLE_VELOCITY:
                flags.append("flag_spindle_below_speed")
            if values["M1_CURRENT_PROGRAM_NUMBER"] != 0:
                # Source warning conflicts with the observed dominant program 1.
                # Audit it without discarding almost all experiments.
                counts["flag_program_nonzero"] += 1
            if flags:
                counts.update(flags)
                counts["suspect_rows"] += 1
                flush()
                continue
            if index != previous_index + 1 or stage != previous_stage:
                flush()
            record = {**base, "machining_process": stage, "sample_index": index,
                      **values}
            clean.append(record)
            pending.append({"sample_index": index, **derived_signals(values)})
            previous_index, previous_stage = index, stage
            if len(pending) == window_samples:
                windows.append({**base, "machining_process": stage,
                                "window_id": f"{experiment_id:02d}_{pending[0]['sample_index']:06d}",
                                "start_sample": pending[0]["sample_index"],
                                "end_sample": pending[-1]["sample_index"],
                                "n_samples": window_samples,
                                **window_features(pending)})
                pending.clear()
        flush()
        kept, extracted = len(clean) - start_clean, len(windows) - start_windows
        if len(rows) != (counts["excluded_incomplete_rows"] + counts["non_cutting_rows"]
                         + counts["invalid_numeric_rows"] + counts["suspect_rows"] + kept):
            raise ValueError("Row accounting failed")
        if kept != extracted * window_samples + counts["short_segment_tail_rows"]:
            raise ValueError("Window accounting failed")
        audit.append({"experiment_id": experiment_id, "split": base["split"],
                      "tool_condition": condition, "machining_finalized": completed,
                      "included": included, "raw_rows": len(rows),
                      **{key: counts[key] for key in (
                          "excluded_incomplete_rows", "non_cutting_rows",
                          "cutting_rows_before_quality_filter", "invalid_numeric_rows",
                          "suspect_rows", "flag_feedrate_50", "flag_x_position_198",
                          "flag_spindle_below_speed", "flag_program_nonzero", "short_segment_tail_rows")},
                      "clean_rows": kept, "windows": extracted})
    train = [row for row in windows if row["split"] == "train"]
    if not train:
        raise ValueError("No training windows were produced")
    constants = [name for name in FEATURES if len({r[name] for r in train}) == 1]
    recommended = [name for name in FEATURES if name not in constants]
    compact = [name for name in recommended if name.split("__")[0] in COMPACT_SIGNALS]
    for split in ("train", "validation", "test"):
        if {r["tool_condition"] for r in windows if r["split"] == split} != {"worn", "unworn"}:
            raise ValueError(f"Both classes required in {split}")
    hashes["train.csv"] = hashlib.sha256((dataset / "train.csv").read_bytes()).hexdigest()
    summary = []
    for split in ("train", "validation", "test"):
        for condition in ("unworn", "worn"):
            subset = [r for r in windows if r["split"] == split and r["tool_condition"] == condition]
            summary.append({"split": split, "tool_condition": condition,
                            "experiments_with_windows": len({r["experiment_id"] for r in subset}),
                            "windows": len(subset)})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cleaned_readings.csv", META + ["sample_index"] + numeric_columns, clean)
    fields = META + ["window_id", "start_sample", "end_sample", "n_samples"] + FEATURES
    write_csv(output / "window_features.csv", fields, windows)
    for split in ("train", "validation", "test"):
        write_csv(output / f"{split}_features.csv", fields,
                  (r for r in windows if r["split"] == split))
    write_csv(output / "cleaning_audit.csv", list(audit[0]), audit)
    write_csv(output / "split_summary.csv", list(summary[0]), summary)
    manifest = {"sample_interval_seconds_assumed_from_source_readme": 0.1,
                "window_samples": window_samples, "window_duration_seconds": window_samples * 0.1,
                "include_incomplete": include_incomplete,
                "raw_readings": sum(r["raw_rows"] for r in audit),
                "cleaned_readings": len(clean), "windows": len(windows),
                "candidate_sensor_features": FEATURES,
                "constant_features_in_training_only": constants,
                "recommended_sensor_features": recommended,
                "compact_sensor_features": compact,
                "min_spindle_velocity": MIN_SPINDLE_VELOCITY,
                "optional_context_features": CONTEXT,
                "target": "tool_worn", "label_mapping": {"unworn": 0, "worn": 1},
                "source_sha256": hashes, "split_summary": summary}
    (output / "feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(clean)} cleaned readings and {len(windows)} windows to {output}")
    print(f"{len(FEATURES)} candidate sensor features; {len(recommended)} nonconstant in training")
    for row in summary:
        print(row)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "Dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "Dataset" / "cleaned")
    parser.add_argument("--window-samples", type=int, default=20)
    parser.add_argument("--include-incomplete", action="store_true")
    args = parser.parse_args()
    build(args.dataset, args.output, args.window_samples, args.include_incomplete)


if __name__ == "__main__":
    main()
