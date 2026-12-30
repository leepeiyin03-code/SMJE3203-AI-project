"""Try three improvements on our ANN and compare them with the CNN on equal terms.

    python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
    python Program/prepare_clean_dataset.py --include-incomplete --window-samples 10 --output Dataset/cleaned_10/with_unfinished
    python Our_model/improve_our_model.py

Rules, fixed before any score was seen:
- Same pairs, answers and ANN ("ANN, 5 s average") as train_our_model.py.
- Unfinished runs: experiments 4, 5, 7 and 16 are added for training only, never scored.
- From normal: subtract the average of unworn training runs at the closest feed rate. The
  recording itself and every left-out pair are never part of its own normal. A normal run
  needs 10 windows, which rules out experiment 5 (one window).
- For each left-out pair, one of the four versions is chosen on the other four pairs.
- Longer decisions average the answers of the last 15 or 30 s, at the same 240 moments.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import itertools
import json
import sys

import numpy as np

import train_our_model as base
from train_our_model import PAIRS, answer_metrics, compare_by_recording, metrics

UNFINISHED = {4, 5, 7, 16}
MIN_WINDOWS = 10
MODEL = "ANN, 5 s average"
VERSIONS = {"as before": (False, False), "+ unfinished runs": (True, False), "+ from normal": (False, True), "+ both": (True, True)}


def load():
    """The usual windows, plus the unfinished runs marked as training only."""
    data = base.load()
    names = json.loads((base.DATA / "feature_manifest.json").read_text(encoding="utf-8"))["compact_sensor_features"]
    usual = base.read_csv(base.DATA / "train_features.csv") + base.read_csv(base.DATA / "validation_features.csv")
    folder = base.DATA / "with_unfinished"
    extra = [row for split in ("train", "validation") for row in base.read_csv(folder / f"{split}_features.csv") if int(row["experiment_id"]) in UNFINISHED]
    if {int(row["experiment_id"]) for row in extra} != UNFINISHED:
        raise ValueError("An unfinished run is missing")
    runs, ends = (np.array([int(row[key]) for row in extra]) for key in ("experiment_id", "end_sample"))
    x = np.array([[float(row[name]) for name in names] for row in extra])
    recent = np.array([x[(runs == run) & (ends > end - base.UPDATE) & (ends <= end)].mean(axis=0) for run, end in zip(runs, ends)])
    data["feed"] = {int(row["experiment_id"]): float(row["feedrate"]) for row in usual + extra}
    data["runs"] = np.concatenate([data["runs"], runs])
    data["y"] = np.concatenate([data["y"], [int(row["tool_worn"]) for row in extra]])
    data["x"] = {1: np.concatenate([data["x"][1], x]), 5: np.concatenate([data["x"][5], recent])}
    return data


def normal_runs(data, run, training):
    """Unworn training runs at the feed rate closest to this run's, without the run itself."""
    unworn = [r for r in training if r != run and not data["y"][data["runs"] == r][0] and np.sum(data["runs"] == r) >= MIN_WINDOWS]
    closest = min(abs(data["feed"][r] - data["feed"][run]) for r in unworn)
    return [r for r in unworn if abs(data["feed"][r] - data["feed"][run]) == closest]


def score_version(data, version, left_out):
    """Answers for every left-out pair, from one ANN trained without any of them."""
    unfinished, from_normal = VERSIONS[version]
    held = [run for pair in left_out for run in pair]
    training = [r for r in sorted(set(data["runs"])) if r not in held and (unfinished or r not in UNFINISHED)]
    average = {r: data["x"][1][data["runs"] == r].mean(axis=0) for r in training}
    shift = {r: np.mean([average[n] for n in normal_runs(data, r, training)], axis=0) if from_normal else 0.0 for r in training + held}
    use = np.isin(data["runs"], training)
    x = np.array([row - shift[run] for row, run in zip(data["x"][5][use], data["runs"][use])])
    models = base.fit(MODEL, {"runs": data["runs"][use], "y": data["y"][use], "x": {5: x}}, [])
    answers = [i for i, a in enumerate(data["answers"]) if a["run"] in held]
    inputs = np.array([data["x"][1][data["answers"][i]["windows"]].mean(axis=0) - shift[data["answers"][i]["run"]] for i in answers])
    return dict(zip(answers, base.predict(models, inputs)))


def longer(data, scores, seconds):
    """Average of the answers given in the last `seconds`, never later ones."""
    runs, at = (np.array([a[key] for a in data["answers"]]) for key in ("run", "at"))
    return np.array([scores[(runs == r) & (at > t - seconds * 10) & (at <= t)].mean() for r, t in zip(runs, at)])


def main():
    data = load()
    outer, inner = {}, {}
    for version in VERSIONS:
        for pair in PAIRS:
            outer[version, pair] = score_version(data, version, [pair])
        for first, second in itertools.combinations(PAIRS, 2):
            scores = score_version(data, version, [first, second])
            for pair, other in ((first, second), (second, first)):
                inner[version, other, pair] = {i: s for i, s in scores.items() if data["answers"][i]["run"] in pair}
        print("trained", version, flush=True)
    chosen, rounds = {}, []
    for pair in PAIRS:
        choices = {v: answer_metrics(data, {i: s for other in PAIRS if other != pair for i, s in inner[v, pair, other].items()})["macro_f1"] for v in VERSIONS}
        best = max(VERSIONS, key=choices.get)
        chosen.update(outer[best, pair])
        rounds.append({"left_out": pair, "chosen": best, "scores_on_other_pairs": choices, "result": answer_metrics(data, outer[best, pair])})
    line = lambda scores: np.array([scores[i] for i in range(len(data["answers"]))])
    models = {"Our improved model": line(chosen), "CNN": np.array([a["cnn"] for a in data["answers"]]),
              **{f"Version: {v}": line({i: s for pair in PAIRS for i, s in outer[v, pair].items()}) for v in VERSIONS}}
    labels, runs = np.array([a["label"] for a in data["answers"]]), np.array([a["run"] for a in data["answers"]])
    report = {"decisions": {name: {f"{s} s": metrics(labels, longer(data, scores, s)) for s in (5, 15, 30)} for name, scores in models.items()},
              "whole_recordings_right": {name: int(sum((scores[runs == r].mean() >= 0.5) == labels[runs == r][0] for r in set(runs))) for name, scores in models.items()},
              "difference_from_cnn": compare_by_recording(data, models["Our improved model"], models["CNN"]),
              "rounds": rounds,
              "recordings": [{"experiment": int(r), "label": int(labels[runs == r][0]), **{name: float(np.mean((scores[runs == r] >= 0.5) == labels[runs == r])) for name, scores in models.items()}} for r in sorted(set(runs))]}
    base.OUTPUT.mkdir(exist_ok=True)
    (base.OUTPUT / "improvements.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{'':32s}" + "".join(f"{s:>9s}" for s in ("5 s", "15 s", "30 s")) + "   unworn   worn (5 s)  recordings right")
    for name, r in report["decisions"].items():
        print(f"{name:32s}" + "".join(f"{r[s]['macro_f1']:9.3f}" for s in r) + f"{r['5 s']['unworn_recall']:9.1%}{r['5 s']['worn_recall']:9.1%}{report['whole_recordings_right'][name]:10d}/10")
    print("\nOurs minus CNN at 5 s, 95% range:", {k: round(v, 3) for k, v in report["difference_from_cnn"].items()})
    for r in rounds:
        print(r["left_out"], r["chosen"], f"{r['result']['macro_f1']:.2f}", {k: round(v, 3) for k, v in r["scores_on_other_pairs"].items()})
    for r in report["recordings"]:
        print(r["experiment"], "worn" if r["label"] else "unworn", *(f"{r[name]:.0%}" for name in models))


if __name__ == "__main__":
    sys.exit(main())
