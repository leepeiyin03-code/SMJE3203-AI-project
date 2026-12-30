"""Trial: our CNN on the raw motor currents of the 2025 CNC Milling Process dataset.

    python get_current.py
    python try_cnn.py

Rules, fixed before any score was seen (the first four are the same as in try_new_dataset.py):
- Worn = last 30% of a tool's life. Leave one tool out; tool 11 is excluded.
- The first three cycles of each tool are its "normal" and are never scored.
- Cycle numbers and cutting settings are not model inputs.
- The comparison is the ANN on current signals, relative to the same three cycles.
- Input: 12 motor currents. Every half second becomes its average and spread, minus the
  tool's own normal. A cycle is read as a series of 10-second pieces; the one cycle shorter
  than that has its last half second repeated to fill one piece.
- One fixed design, no choosing: 8 filters, 200 rounds, three copies averaged.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import try_new_dataset as first
from cnn import CNN
from try_new_dataset import NORMAL_CYCLES, WORN, metrics

HERE = Path(__file__).resolve().parent
STEP, PIECE, ROUNDS, SEEDS = 250, 20, 200, (7, 21, 42)
WORKERS = 2  # more can run out of memory
# 250 readings = 0.5 s, 20 steps = 10 s


def load():
    import csv
    with (HERE / "data" / "FeatureAndMetadata_Milling.csv").open(encoding="utf-8-sig", newline="") as source:
        _, names, *rows = csv.reader(source, delimiter=";")
    file_names = [row[names.index("FileName")] for row in rows if row[names.index("TollIndex")] != "11"]
    features, summary, tool, _, left, life = first.load()
    order = np.zeros(len(tool), int)
    for t in set(tool):
        order[tool == t] = left[tool == t].max() - left[tool == t]
    series = []
    for i, name in enumerate(file_names):
        with np.load(HERE / "data" / "current" / f"{Path(name).stem}.npz") as saved:
            current, signals = saved["current"].astype(float), saved["names"].tolist()
        # The authors' own averages must match, or the raw file belongs to another cycle.
        expected = [summary[i, features.index(f"{signal} - mean")] for signal in signals]
        if not np.allclose(current.mean(axis=0), expected, rtol=1e-3):
            raise ValueError(f"{name} does not match the feature table: {current.mean(axis=0)[:3]} {expected[:3]}")
        steps = len(current) // STEP
        blocks = current[:steps * STEP].reshape(steps, STEP, -1)
        values = np.concatenate([blocks.mean(axis=1), blocks.std(axis=1)], axis=1)
        series.append(np.pad(values, ((0, max(0, PIECE - steps)), (0, 0)), mode="edge"))
    pieces = max(len(s) // PIECE for s in series)
    x, mask = np.zeros((len(series), pieces, PIECE, series[0].shape[1])), np.zeros((len(series), pieces))
    for t in set(tool):
        normal = np.concatenate([series[i] for i in np.flatnonzero((tool == t) & (order < NORMAL_CYCLES))]).mean(axis=0)
        for i in np.flatnonzero(tool == t):
            count = len(series[i]) // PIECE
            x[i, :count] = (series[i][:count * PIECE] - normal).reshape(count, PIECE, -1)
            mask[i, :count] = 1
    return x, mask, tool, (life <= WORN).astype(int), order >= NORMAL_CYCLES, life


def start(*data):
    global DATA
    DATA = data


def train_without(job):
    held_tool, seed = job
    kept = HERE / "data" / "cnn_runs" / f"tool{held_tool}_seed{seed}.npy"  # finished networks survive a restart
    x, mask, tool, y, scored, _ = DATA
    train, held = scored & (tool != held_tool), scored & (tool == held_tool)
    if kept.exists():
        return held, np.load(kept)
    readings = x[train][mask[train] == 1].reshape(-1, x.shape[-1])
    mean, scale = readings.mean(axis=0), readings.std(axis=0)
    a, b = (x[train] - mean) / scale, (x[held] - mean) / scale
    model = CNN(x.shape[-1], seed)
    for _ in range(ROUNDS):
        model.train_round(a, mask[train], y[train])
    result = model.predict(b, mask[held])
    np.save(kept, result)
    print("trained without tool", held_tool, "copy", seed, flush=True)
    return held, result


def main():
    data = load()
    x, mask, tool, y, scored, life = data
    print(f"{len(x)} cycles, {int(mask.sum(axis=1).min())} to {int(mask.sum(axis=1).max())} pieces of 10 s, {x.shape[-1]} channels", flush=True)
    scores = np.zeros(len(y))
    (HERE / "data" / "cnn_runs").mkdir(exist_ok=True)
    jobs = [(t, seed) for t in sorted(set(tool)) for seed in SEEDS]
    with ProcessPoolExecutor(WORKERS, initializer=start, initargs=data) as pool:
        for held, result in pool.map(train_without, jobs):
            scores[held] += result / len(SEEDS)
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    cnn, ann = metrics(y[scored], scores[scored] >= 0.5), saved["overall"][saved["main"]]
    for name, r in (("CNN, raw current", cnn), ("ANN, current summary", ann)):
        print(f"{name:22s} macro F1 {r['macro_f1']:.3f}  unworn {r['unworn_recall']:.0%}  worn {r['worn_recall']:.0%}  {r['confusion_matrix']}")
    print("tool: CNN, ANN | CNN average score early / middle / late")
    per_tool = {}
    for t in sorted(set(tool)):
        k = scored & (tool == t)
        per_tool[str(t)] = metrics(y[k], scores[k] >= 0.5)
        print(f"{t:4d}: {per_tool[str(t)]['macro_f1']:.2f}, {saved['per_tool'][str(t)]['macro_f1']:.2f} | " +
              " / ".join(f"{scores[k & (life > a) & (life <= b)].mean():.2f}" for a, b in ((0.65, 1), (0.3, 0.65), (-1, 0.3))))
    (HERE / "results_cnn.json").write_text(json.dumps({"cnn": cnn, "ann": ann, "per_tool": per_tool}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
