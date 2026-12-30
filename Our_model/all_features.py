"""Do the columns we leave out carry anything useful, or give the answer away?

    python Our_model/all_features.py

Part 1 looks at every numeric column: is its average higher (or lower) for the worn tool in all
five matched pairs, and does it split all 11 development recordings perfectly?
Part 2 gives groups of columns to the same fixed ANN and scores left-out recordings.
Groups were fixed before any score was seen. Experiments 10, 17 and 18 are never opened.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, metrics

ANN = "ANN, 5 s average"
SKIP = {"experiment_id", "sample_index", "tool_worn", "feedrate", "clamp_pressure"}


def load():
    """Window averages of every column, next to the statistics in the prepared feature table."""
    data = base.load()
    rows = base.read_csv(base.DATA / "train_features.csv") + base.read_csv(base.DATA / "validation_features.csv")
    manifest = json.loads((base.DATA / "feature_manifest.json").read_text(encoding="utf-8"))
    readings = {(int(r["experiment_id"]), int(r["sample_index"])): r for r in base.read_csv(base.DATA / "cleaned_readings.csv")
                if int(r["experiment_id"]) not in base.FINAL_TEST}
    first = next(iter(readings.values()))
    columns = [c for c in first if c not in SKIP and first[c].replace(".", "").replace("-", "").replace("e", "").isdigit()]
    raw = np.array([[np.mean([float(readings[int(r["experiment_id"]), i][c]) for i in range(int(r["start_sample"]), int(r["end_sample"]) + 1)]) for c in columns] for r in rows])
    stats = [name for name in rows[0] if "__" in name]
    table = np.array([[float(r[name]) for name in stats] for r in rows])
    settings = np.array([[float(r["feedrate"]), float(r["clamp_pressure"])] for r in rows])
    ends = np.array([int(r["end_sample"]) for r in rows])
    data["recent"] = [np.flatnonzero((data["runs"] == run) & (ends > end - base.UPDATE) & (ends <= end)) for run, end in zip(data["runs"], ends)]
    data["tool"] = {run: int(data["y"][data["runs"] == run][0]) for run in sorted(set(data["runs"]))}
    current = [i for i, n in enumerate(stats) if n in manifest["compact_sensor_features"]]
    z_motor = [i for i, n in enumerate(stats) if n.startswith(("Z1_CurrentFeedback", "Z1_OutputCurrent"))]
    motion = [i for i in range(len(stats)) if i not in current and i not in z_motor]
    place = [i for i, c in enumerate(columns) if c.endswith(("ActualPosition", "CommandPosition", "SetPosition")) and not c.startswith("S1")]
    height = [i for i in place if columns[i].startswith("Z1")]
    rest = [i for i, c in enumerate(columns) if c not in {columns[j] for j in place} and not c.endswith(("CurrentFeedback", "OutputCurrent", "OutputPower", "Velocity", "Acceleration"))]
    now = table[:, current]
    data["groups"] = {"Current and power (what we use)": now, "+ speed, acceleration, tracking error": np.hstack([now, table[:, motion]]),
                      "+ Z motor current": np.hstack([now, table[:, z_motor]]), "+ feed rate and clamp pressure": np.hstack([now, settings]),
                      "+ voltage, program and other columns": np.hstack([now, raw[:, rest]]), "Only speed, acceleration, tracking error": table[:, motion],
                      "Only X and Y position": raw[:, [i for i in place if i not in height]], "Only cutting height (Z position)": raw[:, height]}
    data["columns"], data["raw_means"], data["rest"] = columns, raw, [columns[i] for i in rest]
    return data


def score(job):
    data, x = job
    inputs = {**data, "x": {1: x, 5: np.array([x[g].mean(axis=0) for g in data["recent"]])}}
    result = np.zeros(len(data["answers"]))
    for pair in PAIRS:
        for i, s in base.score_pair(ANN, inputs, pair, base.fit(ANN, inputs, [pair]))[1].items():
            result[i] = s
    return result


def screen(data):
    tool, found = data["tool"], []
    for i, column in enumerate(data["columns"]):
        average = {run: data["raw_means"][data["runs"] == run, i].mean() for run in tool}
        gaps = [average[worn] - average[unworn] for unworn, worn in PAIRS]
        worn, unworn = ([average[r] for r in tool if tool[r] == t] for t in (1, 0))
        found.append({"column": column, "constant": bool(np.ptp(data["raw_means"][:, i]) < 1e-9), "pairs_same_direction": int(max(sum(g > 1e-9 for g in gaps), sum(g < -1e-9 for g in gaps))),
                      "splits_all_recordings": bool(min(worn) > max(unworn) or max(worn) < min(unworn)), "unworn": float(np.mean(unworn)), "worn": float(np.mean(worn))})
    return found


def main():
    data = load()
    labels = np.array([a["label"] for a in data["answers"]])
    columns = screen(data)
    slim = {k: v for k, v in data.items() if k in ("runs", "y", "answers", "recent")}
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(data["groups"], pool.map(score, [(slim, x) for x in data["groups"].values()])))
    report = {"columns": columns, "other_columns": data["rest"], "groups": {name: {"inputs": data["groups"][name].shape[1], **{str(s): metrics(labels, longer(data, v, s)) for s in (5, 30)}} for name, v in results.items()}}
    (base.OUTPUT / "all_features.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(len(columns), "columns; constant:", [c["column"] for c in columns if c["constant"]])
    print("split all 11 recordings perfectly:", [(c["column"], round(c["unworn"], 3), round(c["worn"], 3)) for c in columns if c["splits_all_recordings"]])
    print("same direction in all 5 pairs:", [(c["column"], round(c["unworn"], 4), round(c["worn"], 4)) for c in columns if c["pairs_same_direction"] == 5 and not c["splits_all_recordings"]])
    print("other columns:", data["rest"])
    for name, r in report["groups"].items():
        print(f"{name:42s}{r['inputs']:4d} inputs  5 s {r['5']['macro_f1']:.3f} (unworn {r['5']['unworn_recall']:.0%}, worn {r['5']['worn_recall']:.0%})  30 s {r['30']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
