"""Can the team's CNN be trained in a better way?

    python Our_model/train_cnn_differently.py

The network is the team's, unchanged. Only the training differs. Rules, fixed first:
- Six methods: as now, equal weight per recording, small noise, random level shifts, stronger
  regularisation, and averaging the weights of the last 20 rounds.
- Always 100 rounds and three copies. Noise and shifts are added to training windows only.
- For each left-out pair, the method is chosen by macro F1 on the other four pairs.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import train_our_cnn as raw_data
import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, answer_metrics, compare_by_recording, metrics

sys.path.insert(0, str(base.ROOT / "Program"))
from compare_cnn import RECIPE  # noqa: E402
from train_temporal_cnn import TemporalCNN  # noqa: E402

ROUNDS, SEEDS, BATCH = 100, (7, 21, 42), 64
METHODS = {"as now": {}, "equal weight per recording": {"equal": True}, "small noise": {"noise": 0.2}, "random level shifts": {"shift": 0.3},
           "stronger regularisation": {"alpha": 3.0}, "average of last 20 rounds": {"last": 20}}


def start(data):
    global DATA
    DATA = data


def work(job):
    method, left_out, seed = job
    options, raw, runs = METHODS[method], DATA["raw"], DATA["runs"]
    held = np.isin(runs, [r for pair in left_out for r in pair])
    use = np.flatnonzero(~held)
    readings = raw[use].reshape(-1, raw.shape[-1])
    scaled = (raw - readings.mean(axis=0)) / readings.std(axis=0)
    x, y, rng = scaled[use], DATA["y"][use], np.random.default_rng([seed, 99])
    model = TemporalCNN(raw.shape[-1], seed, dict(RECIPE, batch_size=BATCH, alpha=options.get("alpha", RECIPE["alpha"])))
    counts = {r: np.sum(runs[use] == r) for r in set(runs[use])}
    weight = np.array([len(use) / len(counts) / counts[r] for r in runs[use]]) if options.get("equal") else np.ones(len(use))
    kept = []
    for done in range(1, ROUNDS + 1):
        inputs = x
        if "noise" in options:
            inputs = x + rng.normal(0, options["noise"], x.shape)
        if "shift" in options:  # one shift per signal for the whole window
            inputs = x + rng.normal(0, options["shift"], (len(x), 1, x.shape[2]))
        order = model.rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            pick = order[i:i + BATCH]
            model.optimizer.update(model.parameters, model.loss_gradients(inputs[pick], y[pick], len(x), sample_weight=weight[pick])[1])
        if done > ROUNDS - options.get("last", 0):
            kept.append([p.copy() for p in model.parameters])
    if kept:
        model.parameters = [np.mean(p, axis=0) for p in zip(*kept)]
    score = np.full(len(raw), np.nan)
    score[held] = model.predict(scaled[held])
    return job, {i: float(score[a["windows"]].mean()) for i, a in enumerate(DATA["answers"]) if held[a["windows"][0]]}


def main():
    data = raw_data.load()
    labels = np.array([a["label"] for a in data["answers"]])
    folds = [(pair,) for pair in PAIRS] + list(itertools.combinations(PAIRS, 2))
    with ProcessPoolExecutor(8, initializer=start, initargs=(data,)) as pool:
        done = dict(pool.map(work, [(m, f, s) for m in METHODS for f in folds for s in SEEDS], chunksize=6))
    scores = {(m, f): {i: float(np.mean([done[m, f, s][i] for s in SEEDS])) for i in done[m, f, SEEDS[0]]} for m in METHODS for f in folds}
    chosen, rounds = {}, []
    for pair in PAIRS:
        without = lambda m, other: scores[m, (pair, other) if (pair, other) in folds else (other, pair)]
        choices = {m: answer_metrics(data, {i: s for other in PAIRS if other != pair for i, s in without(m, other).items() if data["answers"][i]["run"] in other})["macro_f1"] for m in METHODS}
        best = max(METHODS, key=choices.get)
        chosen.update(scores[best, (pair,)])
        rounds.append({"left_out": pair, "chosen": best, "scores_on_other_pairs": choices})
    line = lambda d: np.array([d[i] for i in range(len(labels))])
    lines = {"chosen each round": line(chosen), **{m: line({i: s for pair in PAIRS for i, s in scores[m, (pair,)].items()}) for m in METHODS}}
    report = {"scores": {n: {str(s): metrics(labels, longer(data, v, s)) for s in (5, 30)} for n, v in lines.items()}, "rounds": rounds,
              "chosen_minus_as_now": compare_by_recording(data, lines["chosen each round"], lines["as now"])}
    (base.OUTPUT / "train_cnn_differently.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for n, r in report["scores"].items():
        print(f"{n:28s}", *(f"{s} s: {m['macro_f1']:.3f} (unworn {m['unworn_recall']:.0%}, worn {m['worn_recall']:.0%})" for s, m in r.items()), sep="  ")
    for r in rounds:
        print(r["left_out"], r["chosen"], {k: round(v, 3) for k, v in r["scores_on_other_pairs"].items()})
    print("chosen minus as now", {k: round(v, 3) for k, v in report["chosen_minus_as_now"].items()})


if __name__ == "__main__":
    main()
