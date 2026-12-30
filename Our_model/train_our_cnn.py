"""Train our own small CNN and compare it with the team's CNN and our ANN on equal terms.

    python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
    python Our_model/train_our_cnn.py

Rules, fixed before any score was seen:
- Same five left-out pairs and five-second answers as the saved CNN results.
- Inputs: the nine raw current and power signals, ten readings per window, in order.
- Eight filters over three readings, ReLU, then the average AND the peak of each filter.
- Two versions: one window at a time, or up to five windows (five seconds) at once.
- For each left-out pair, the version and number of training rounds are chosen by macro F1
  on the other four pairs. Three copies (seeds 7, 21, 42) are averaged.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import train_our_model as base
from train_our_model import PAIRS, SEEDS, UPDATE, answer_metrics, compare_by_recording, metrics

SIGNALS = [f"{axis}_{kind}" for axis in ("S1", "X1", "Y1") for kind in ("CurrentFeedback", "OutputPower", "OutputCurrent")]
WINDOW, MOST, FILTERS, WIDTH = 10, 5, 8, 3
RATE, ALPHA, BATCH = 0.003, 1.0, 64
ROUNDS = (40, 100, 200, 300)
VERSIONS = {"1 s": 1, "5 s": MOST}


class CNN:
    """x: samples x windows x readings x signals. mask: 1 where a sample has that window."""

    def __init__(self, channels, seed):
        self.rng = np.random.default_rng(seed)
        self.p = [self.rng.normal(0, np.sqrt(2 / (WIDTH * channels)), (WIDTH * channels, FILTERS)), np.zeros(FILTERS),
                  self.rng.normal(0, np.sqrt(1 / (2 * FILTERS)), 2 * FILTERS), np.zeros(1)]
        self.m, self.v, self.step = [np.zeros_like(p) for p in self.p], [np.zeros_like(p) for p in self.p], 0

    def forward(self, x, mask):
        n, w, t, c = x.shape
        steps = t - WIDTH + 1
        patches = np.stack([x[:, :, i:i + WIDTH].reshape(n, w, WIDTH * c) for i in range(steps)], axis=2)
        z = patches @ self.p[0] + self.p[1]
        hidden, share = np.maximum(z, 0), (mask / mask.sum(axis=1, keepdims=True))[:, :, None]
        peak = hidden.argmax(axis=2)
        pooled = np.concatenate([hidden.mean(axis=2), hidden.max(axis=2)], axis=2)
        summary = (pooled * share).sum(axis=1)
        return summary @ self.p[2] + self.p[3], (patches, z, peak, share, summary)

    def loss_gradients(self, x, mask, y, size):
        logit, (patches, z, peak, share, summary) = self.forward(x, mask)
        error = (1 / (1 + np.exp(-logit)) - y) / len(y)
        back = error[:, None, None] * self.p[2] * share                     # samples x windows x 2 filters
        dz = np.repeat(back[:, :, None, :FILTERS] / z.shape[2], z.shape[2], axis=2)
        dz += back[:, :, None, FILTERS:] * (np.arange(z.shape[2])[None, None, :, None] == peak[:, :, None, :])
        dz *= z > 0
        gradients = [patches.reshape(-1, patches.shape[-1]).T @ dz.reshape(-1, FILTERS) + ALPHA / size * self.p[0], dz.sum(axis=(0, 1, 2)),
                     summary.T @ error + ALPHA / size * self.p[2], np.array([error.sum()])]
        loss = np.mean(np.logaddexp(0, logit) - y * logit) + ALPHA / (2 * size) * (np.sum(self.p[0] ** 2) + np.sum(self.p[2] ** 2))
        return float(loss), gradients

    def train_round(self, x, mask, y):
        order = self.rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            pick = order[start:start + BATCH]
            self.step += 1
            for i, g in enumerate(self.loss_gradients(x[pick], mask[pick], y[pick], len(y))[1]):  # Adam
                self.m[i] = 0.9 * self.m[i] + 0.1 * g
                self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
                self.p[i] -= RATE * self.m[i] / (1 - 0.9 ** self.step) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.step)) + 1e-8)

    def predict(self, x, mask):
        return 1 / (1 + np.exp(-self.forward(x, mask)[0]))


def load():
    """Raw signals of every development window, and which windows belong to each sample."""
    data = base.load()
    rows = base.read_csv(base.DATA / "train_features.csv") + base.read_csv(base.DATA / "validation_features.csv")
    raw = {run: base.read_csv(base.ROOT / "Dataset" / f"experiment_{run:02d}.csv") for run in sorted(set(data["runs"]))}
    windows = []
    for row in rows:
        part = raw[int(row["experiment_id"])][int(row["start_sample"]):int(row["end_sample"]) + 1]
        window = np.array([[float(r[name]) for name in SIGNALS] for r in part])
        if len(window) != WINDOW or not np.allclose(window.mean(axis=0), [float(row[f"{name}__mean"]) for name in SIGNALS], rtol=0, atol=1e-9):
            raise ValueError(f"Raw readings differ from window {row['window_id']}")
        windows.append(window)
    data["raw"], ends = np.array(windows), np.array([int(row["end_sample"]) for row in rows])
    data["recent"] = [np.flatnonzero((data["runs"] == run) & (ends > end - UPDATE) & (ends <= end)) for run, end in zip(data["runs"], ends)]
    return data


def stack(raw, groups, size):
    x, mask = np.zeros((len(groups), size, *raw.shape[1:])), np.zeros((len(groups), size))
    for i, group in enumerate(groups):
        x[i, :len(group)], mask[i, :len(group)] = raw[group], 1
    return x, mask


def train_without(job):
    """Answers for the left-out pairs after each number of rounds, for one seed."""
    version, left_out, seed = job
    data, held = DATA, [run for pair in left_out for run in pair]
    train = np.flatnonzero(~np.isin(data["runs"], held))
    readings = data["raw"][train].reshape(-1, len(SIGNALS))
    raw = (data["raw"] - readings.mean(axis=0)) / readings.std(axis=0)      # scaling from training windows only
    answers = [i for i, a in enumerate(data["answers"]) if a["run"] in held]
    size = VERSIONS[version]
    x, mask = stack(raw, [[i] if size == 1 else data["recent"][i] for i in train], size)
    if size == 1:
        tested = np.concatenate([data["answers"][i]["windows"] for i in answers])
        test = stack(raw, [[w] for w in tested], 1)
    else:
        test = stack(raw, [data["answers"][i]["windows"] for i in answers], size)
    model, result = CNN(len(SIGNALS), seed), {}
    for done in range(1, max(ROUNDS) + 1):
        model.train_round(x, mask, data["y"][train])
        if done in ROUNDS:
            scores = model.predict(*test)
            if size == 1:
                window = dict(zip(tested, scores))
                scores = [np.mean([window[w] for w in data["answers"][i]["windows"]]) for i in answers]
            result[done] = dict(zip(answers, map(float, scores)))
    return job, result


def start(data):
    global DATA
    DATA = data


def main():
    data = load()
    folds = [(pair,) for pair in PAIRS] + list(itertools.combinations(PAIRS, 2))
    jobs = [(version, fold, seed) for version in VERSIONS for fold in folds for seed in SEEDS]
    scores = {}
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1), initializer=start, initargs=(data,)) as pool:
        for (version, fold, seed), result in pool.map(train_without, jobs):
            for rounds, answers in result.items():
                for i, s in answers.items():
                    scores.setdefault((version, rounds, fold), {}).setdefault(i, []).append(s)
    scores = {key: {i: float(np.mean(s)) for i, s in value.items()} for key, value in scores.items()}
    options, chosen, rounds_report = list(itertools.product(VERSIONS, ROUNDS)), {}, []
    without = lambda option, a, b: scores[(*option, (a, b) if (a, b) in folds else (b, a))]
    fixed = {version: {} for version in VERSIONS}
    for pair in PAIRS:
        choices = {option: answer_metrics(data, {i: s for other in PAIRS if other != pair for i, s in without(option, pair, other).items()
                                                 if data["answers"][i]["run"] in other})["macro_f1"] for option in options}
        best = max(options, key=choices.get)
        chosen.update(scores[(*best, (pair,))])
        for version in VERSIONS:
            own = max((o for o in options if o[0] == version), key=choices.get)
            fixed[version].update(scores[(*own, (pair,))])
        rounds_report.append({"left_out": pair, "chosen": best, "scores_on_other_pairs": {f"{v}, {r} rounds": s for (v, r), s in choices.items()},
                              "result": answer_metrics(data, scores[(*best, (pair,))])})
    line = lambda values: np.array([values[i] for i in range(len(data["answers"]))])
    labels, runs = np.array([a["label"] for a in data["answers"]]), np.array([a["run"] for a in data["answers"]])
    ours_first = np.array([float(row["our_score"]) for row in base.read_csv(base.OUTPUT / "answers.csv")])
    models = {"Our CNN": line(chosen), "Lee's CNN": np.array([a["cnn"] for a in data["answers"]]), "Our first model": ours_first,
              "Our CNN, always 1 s": line(fixed["1 s"]), "Our CNN, always 5 s": line(fixed["5 s"])}
    import improve_our_model as trial
    report = {"values_to_learn": int(sum(p.size for p in CNN(len(SIGNALS), 0).p)),
              "decisions": {name: {f"{s} s": metrics(labels, trial.longer(data, v, s)) for s in (5, 15, 30)} for name, v in models.items()},
              "whole_recordings_right": {name: int(sum((v[runs == r].mean() >= 0.5) == labels[runs == r][0] for r in set(runs))) for name, v in models.items()},
              "difference_from_lee": compare_by_recording(data, models["Our CNN"], models["Lee's CNN"]), "rounds": rounds_report,
              "recordings": [{"experiment": int(r), "label": int(labels[runs == r][0]), **{name: float(np.mean((v[runs == r] >= 0.5) == labels[runs == r])) for name, v in models.items()}} for r in sorted(set(runs))]}
    (base.OUTPUT / "our_cnn.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{report['values_to_learn']} values to learn\n{'':22s}" + "".join(f"{s:>8s}" for s in ("5 s", "15 s", "30 s")) + "  unworn    worn  recordings")
    for name, r in report["decisions"].items():
        print(f"{name:22s}" + "".join(f"{r[s]['macro_f1']:8.3f}" for s in r) + f"{r['5 s']['unworn_recall']:8.1%}{r['5 s']['worn_recall']:8.1%}{report['whole_recordings_right'][name]:6d}/10")
    print("Our CNN minus Lee's, 95% range:", {k: round(v, 3) for k, v in report["difference_from_lee"].items()})
    for r in rounds_report:
        print(r["left_out"], r["chosen"], f"{r['result']['macro_f1']:.2f}", {k: round(v, 2) for k, v in r["scores_on_other_pairs"].items()})
    for r in report["recordings"]:
        print(r["experiment"], "worn" if r["label"] else "unworn", *(f"{r[name]:.0%}" for name in models))


if __name__ == "__main__":
    sys.exit(main())
