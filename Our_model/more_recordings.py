"""Would more recordings raise the score?

    python Our_model/more_recordings.py

Rules, fixed before any score was seen:
- The same fixed ANN ("ANN, 5 s average") is trained on 2, 4, 6 or 8 recordings, half worn and
  half unworn, drawn at random from the nine that do not include the left-out pair.
- Check: 8 recordings with a random half of their windows, about as much data as 4 recordings.
- Up to 12 different draws per size. Every draw is scored on all five left-out pairs.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import itertools
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, metrics

ANN, SIZES, DRAWS, HALF = "ANN, 5 s average", (2, 4, 6, 8), 12, 8.5  # 8.5 marks "8 recordings, half the windows"


def plan(data):
    """For every pair and size: random, different, balanced sets of training recordings."""
    rng, tool, jobs = np.random.default_rng(0), {int(r): int(data["y"][data["runs"] == r][0]) for r in set(data["runs"])}, []
    for p, pair in enumerate(PAIRS):
        unworn, worn = ([r for r in sorted(tool) if r not in pair and tool[r] == t] for t in (0, 1))
        for size in SIZES:
            sets = [a + b for a in itertools.combinations(unworn, size // 2) for b in itertools.combinations(worn, size // 2)]
            order = rng.permutation(len(sets))[:DRAWS]
            jobs += [(p, size, draw, sets[order[draw % len(order)]]) for draw in range(DRAWS)]
    return jobs


def start(data):
    global DATA
    DATA = data


def work(job):
    p, size, draw, recordings = job
    use = np.isin(DATA["runs"], recordings)
    if size == HALF:
        use &= np.random.default_rng([p, draw]).random(len(use)) < 0.5
    warnings.filterwarnings("ignore", message="Got `batch_size`")  # two recordings can hold fewer than 64 windows
    if set(recordings) & set(PAIRS[p]):
        raise ValueError("A left-out recording is in the training set")
    models = base.fit(ANN, {"runs": DATA["runs"][use], "y": DATA["y"][use], "x": {5: DATA["x"][5][use]}}, [])
    return job, base.score_pair(ANN, DATA, PAIRS[p], models)[1]


def main():
    data = base.load()
    labels, scores = np.array([a["label"] for a in data["answers"]]), {}
    jobs = plan(data)
    jobs += [(p, HALF, draw, recordings) for p, size, draw, recordings in jobs if size == 8]
    key = lambda job: job if job[1] == HALF else (job[0], job[3])
    unique = {key(job): job for job in jobs}
    with ProcessPoolExecutor(8, initializer=start, initargs=(data,)) as pool:
        done = {key(job): result for job, result in pool.map(work, unique.values(), chunksize=4)}
    for p, size, draw, recordings in jobs:
        line = scores.setdefault((size, draw), np.zeros(len(labels)))
        for i, s in done[key((p, size, draw, recordings))].items():
            line[i] = s
    report = {"draws": DRAWS, "different_sets_per_pair": {str(s): len({j[3] for j in jobs if j[0] == 0 and j[1] == s}) for s in SIZES}, "sizes": {}}
    count = lambda recordings: int(np.isin(data["runs"], recordings).sum())
    report["average_windows"] = {str(s): float(np.mean([count(j[3]) for j in jobs if j[1] == s])) * (0.5 if s == HALF else 1) for s in (*SIZES, HALF)}
    for size in (*SIZES, HALF):
        report["sizes"][str(size)] = {str(sec): [metrics(labels, longer(data, scores[size, d], sec))["macro_f1"] for d in range(DRAWS)] for sec in (5, 30)}
    (base.OUTPUT / "more_recordings.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(report["different_sets_per_pair"], report["average_windows"])
    for size, r in report["sizes"].items():
        print(size, "recordings", *(f"{sec} s: mean {np.mean(v):.3f}, from {min(v):.3f} to {max(v):.3f}" for sec, v in r.items()), sep="  ")


if __name__ == "__main__":
    main()
