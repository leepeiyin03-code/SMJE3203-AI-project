"""Does comparing the same point on the cutting path make wear easier to see?

    python Our_model/path_correction.py

Rules, fixed before any score was seen:
- Every recording cuts the same S shape. For each 3 x 3 mm cell and cutting direction, the
  usual rise or fall of each signal is learned from training recordings only, and removed.
- A training recording is corrected with the other training recordings, never with itself.
- The model is the same fixed ANN ("ANN, 5 s average"). Only its inputs change.
- Experiments 10, 17 and 18 (final test) are never opened.

It also checks whether the recorded cutting height gives the answer away.
"""
import json
from collections import Counter

import numpy as np

import train_our_cnn as raw_data
import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, compare_by_recording, metrics

ANN, CELL, MIN_READINGS = "ANN, 5 s average", 3, 5


def load():
    data = raw_data.load()
    rows = base.read_csv(base.DATA / "train_features.csv") + base.read_csv(base.DATA / "validation_features.csv")
    runs = sorted(set(data["runs"]))
    files = {run: base.read_csv(base.ROOT / "Dataset" / f"experiment_{run:02d}.csv") for run in runs}
    data["cells"], data["height"] = [], {run: Counter() for run in runs}
    for row in rows:
        run, up = int(row["experiment_id"]), row["machining_process"].endswith("Up")
        part = files[run][int(row["start_sample"]):int(row["end_sample"]) + 1]
        data["cells"].append([(up, int(float(r["X1_ActualPosition"]) // CELL), int(float(r["Y1_ActualPosition"]) // CELL)) for r in part])
        data["height"][run].update(round(float(r["Z1_ActualPosition"]) % 1, 1) for r in part)
    return data


def cell_sums(data):
    """Per recording: how far each signal is from the recording's own average, summed in every cell."""
    result = {}
    for run in sorted(set(data["runs"])):
        windows = np.flatnonzero(data["runs"] == run)
        average, cells = data["raw"][windows].reshape(-1, data["raw"].shape[-1]).mean(axis=0), {}
        for w in windows:
            for cell, reading in zip(data["cells"][w], data["raw"][w]):
                entry = cells.setdefault(cell, [np.zeros(len(average)), 0])
                entry[0] += reading - average
                entry[1] += 1
        result[run] = cells
    return result


def corrected(data, sums, run, sources):
    """The recording's windows without the usual path pattern of the source recordings."""
    windows, pattern = np.flatnonzero(data["runs"] == run), {}
    for cell in {c for w in windows for c in data["cells"][w]}:
        found = [sums[s][cell] for s in sources if cell in sums[s]]
        count = sum(n for _, n in found)
        pattern[cell] = sum(total for total, _ in found) / count if count >= MIN_READINGS else 0.0
    return {w: data["raw"][w] - np.array([np.broadcast_to(pattern[c], data["raw"].shape[-1]) for c in data["cells"][w]]) for w in windows}


def features(window):
    return np.concatenate([window.mean(axis=0), window.std(axis=0), np.sqrt((window ** 2).mean(axis=0)), np.ptp(window, axis=0)])


def score(data, correct):
    sums, result = cell_sums(data), np.zeros(len(data["answers"]))
    for pair in PAIRS:
        training = [r for r in sorted(set(data["runs"])) if r not in pair]
        x = np.zeros((len(data["raw"]), 36))
        for run in sorted(set(data["runs"])):
            windows = corrected(data, sums, run, [s for s in training if s != run]) if correct else {w: data["raw"][w] for w in np.flatnonzero(data["runs"] == run)}
            for w, window in windows.items():
                x[w] = features(window)
        inputs = {**data, "x": {1: x, 5: np.array([x[group].mean(axis=0) for group in data["recent"]])}}
        for i, s in base.score_pair(ANN, inputs, pair, base.fit(ANN, inputs, [pair]))[1].items():
            result[i] = s
    return result


def main():
    data = load()
    labels, runs = (np.array([a[key] for a in data["answers"]]) for key in ("label", "run"))
    models = {"ANN": score(data, False), "ANN, path removed": score(data, True)}
    tool = {run: int(data["y"][data["runs"] == run][0]) for run in sorted(set(data["runs"]))}
    height = {int(run): {"worn": tool[run], "usual_decimal": float(c.most_common(1)[0][0]), "share": c.most_common(1)[0][1] / sum(c.values())} for run, c in data["height"].items()}
    report = {"scores": {name: {str(s): metrics(labels, longer(data, v, s)) for s in (5, 30)} for name, v in models.items()},
              "removed_minus_before": compare_by_recording(data, models["ANN, path removed"], models["ANN"]), "cutting_height": height}
    (base.OUTPUT / "path_correction.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, r in report["scores"].items():
        print(f"{name:20s}", *(f"{s} s: {m['macro_f1']:.3f} unworn {m['unworn_recall']:.0%} worn {m['worn_recall']:.0%} {m['confusion_matrix']}" for s, m in r.items()), sep="  ")
    print("difference at 5 s", {k: round(v, 3) for k, v in report["removed_minus_before"].items()})
    print({int(r): [f"{np.mean(((v >= .5) == labels)[runs == r]):.0%}" for v in models.values()] for r in sorted(set(runs))})
    print("cutting height:", {r: ("worn" if h["worn"] else "unworn", h["usual_decimal"], f"{h['share']:.0%}") for r, h in height.items()})


if __name__ == "__main__":
    main()
