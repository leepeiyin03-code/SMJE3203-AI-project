"""What could raise the team's CNN: more recordings, or more copies averaged?

    python Our_model/improve_cnn.py

Uses the team's own network from Program/train_temporal_cnn.py, unchanged. Rules, fixed first:
- Always 100 training rounds, the length chosen most often in the saved results.
- More recordings: the same balanced random sets of 2, 4, 6 and 8 as more_recordings.py.
- More copies: all nine available recordings, averaging 3 copies (as now) or 10.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import more_recordings as growth
import train_our_cnn as raw_data
import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, metrics

sys.path.insert(0, str(base.ROOT / "Program"))
from compare_cnn import RECIPE  # noqa: E402
from train_temporal_cnn import SIGNAL_GROUPS, TemporalCNN  # noqa: E402

ROUNDS, SEEDS, MORE = 100, (7, 21, 42), (7, 21, 42, 1, 2, 3, 4, 5, 6, 8)


def start(data):
    global DATA
    DATA = data


def work(job):
    pair, recordings, seed = job
    if set(recordings) & set(PAIRS[pair]):
        raise ValueError("A left-out recording is in the training set")
    raw, use = DATA["raw"], np.isin(DATA["runs"], recordings)
    readings = raw[use].reshape(-1, raw.shape[-1])
    scaled = (raw - readings.mean(axis=0)) / readings.std(axis=0)
    model = TemporalCNN(raw.shape[-1], seed, dict(RECIPE, batch_size=64))
    for _ in range(ROUNDS):
        model.train_epoch(scaled[use], DATA["y"][use])
    held = np.isin(DATA["runs"], PAIRS[pair])
    score = np.full(len(raw), np.nan)
    score[held] = model.predict(scaled[held])
    return job, {i: float(score[a["windows"]].mean()) for i, a in enumerate(DATA["answers"]) if a["run"] in PAIRS[pair]}


def main():
    data = raw_data.load()
    if raw_data.SIGNALS != SIGNAL_GROUPS["all_9"]:
        raise ValueError("Signal order differs from the team's CNN")
    labels, everything = np.array([a["label"] for a in data["answers"]]), sorted({int(r) for r in data["runs"]})
    sets = growth.plan(data)
    full = {p: tuple(r for r in everything if r not in pair) for p, pair in enumerate(PAIRS)}
    jobs = sorted({(p, recordings, seed) for p, _, _, recordings in sets for seed in SEEDS} | {(p, full[p], seed) for p in full for seed in MORE})
    with ProcessPoolExecutor(8, initializer=start, initargs=(data,)) as pool:
        done = dict(pool.map(work, jobs, chunksize=6))

    def answers(chosen, seeds):
        line = np.zeros(len(labels))
        for p, recordings in chosen.items():
            for i in done[p, recordings, seeds[0]]:
                line[i] = np.mean([done[p, recordings, seed][i] for seed in seeds])
        return line

    report = {"recordings": {}, "copies": {}}
    for size in growth.SIZES:
        lines = [answers({p: r for p, s, d, r in sets if s == size and d == draw}, SEEDS) for draw in range(growth.DRAWS)]
        report["recordings"][str(size)] = {str(sec): [metrics(labels, longer(data, v, sec))["macro_f1"] for v in lines] for sec in (5, 30)}
    for name, seeds in (("3 copies", SEEDS), ("10 copies", MORE)):
        report["copies"][name] = {str(sec): metrics(labels, longer(data, answers(full, seeds), sec)) for sec in (5, 30)}
    report["single_copies_5s"] = [metrics(labels, answers(full, (seed,)))["macro_f1"] for seed in MORE]
    (base.OUTPUT / "improve_cnn.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for size, r in report["recordings"].items():
        print(size, "recordings", *(f"{sec} s: mean {np.mean(v):.3f} ({min(v):.2f} to {max(v):.2f})" for sec, v in r.items()), sep="  ")
    for name, r in report["copies"].items():
        print("all 9,", name, *(f"{sec} s: {m['macro_f1']:.3f} unworn {m['unworn_recall']:.0%} worn {m['worn_recall']:.0%}" for sec, m in r.items()), sep="  ")
    print("single copies, 5 s:", [round(v, 2) for v in report["single_copies_5s"]])


if __name__ == "__main__":
    main()
