"""Train our own tool wear model and compare it with the team's CNN on equal terms.

    python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
    python Our_model/train_our_model.py

Rules, fixed before any score was seen:
- Same five left-out pairs, windows and five-second answers as the saved CNN results.
- Inputs: 36 numbers (mean, spread, RMS and range of nine current and power signals).
- An answer uses only the windows that finished in the last five seconds, like the CNN.
- For each left-out pair, one of the five candidates is chosen by its macro F1 on the other
  four pairs. The left-out pair is scored once, by a model that never saw it.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import csv
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
DATA, SAVED = ROOT / "Dataset" / "cleaned_10", ROOT / "Results" / "original_cnn" / "reference"
OUTPUT = Path(__file__).resolve().parent / "results"
PAIRS = [(1, 6), (2, 8), (3, 15), (11, 13), (12, 14)]
FINAL_TEST = {10, 17, 18}
SEEDS = (7, 21, 42)
UPDATE = 50  # readings between two answers: five seconds


def ann(seed):
    return MLPClassifier((16,), alpha=1.0, batch_size=64, max_iter=200, n_iter_no_change=200, random_state=seed)


# name: (seconds of context, model for one seed, seeds to average)
CANDIDATES = {
    "ANN, 1 s": (1, ann, SEEDS),
    "ANN, 5 s average": (5, ann, SEEDS),
    "Logistic regression, 5 s average": (5, lambda seed: LogisticRegression(C=0.1, max_iter=2000), (0,)),
    "Extra trees, 5 s average": (5, lambda seed: ExtraTreesClassifier(300, min_samples_leaf=5, random_state=seed), (7,)),
    "SVM, 5 s average": (5, lambda seed: SVC(C=1.0), (0,)),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def load():
    """Development windows and the five-second answers that the CNN was scored on."""
    features = json.loads((DATA / "feature_manifest.json").read_text(encoding="utf-8"))["compact_sensor_features"]
    rows = read_csv(DATA / "train_features.csv") + read_csv(DATA / "validation_features.csv")
    runs = np.array([int(row["experiment_id"]) for row in rows])
    if set(runs) & FINAL_TEST:
        raise ValueError("A final test recording is in the development data")
    ends = np.array([int(row["end_sample"]) for row in rows])
    x = np.array([[float(row[name]) for name in features] for row in rows])
    # Average of the windows that finished in the last five seconds, never later ones.
    recent = np.array([x[(runs == run) & (ends > end - UPDATE) & (ends <= end)].mean(axis=0) for run, end in zip(runs, ends)])
    answers = [{"run": int(row["experiment_id"]), "at": round(float(row["tick_seconds"]) * 10), "label": int(row["actual"]),
                "cnn": float(row["original_cnn_score"]), "count": int(row["count"])}
               for row in read_csv(SAVED / "five_second_updates.csv")
               if row["active_within_recording"] == "True" and int(row["count"])]
    for answer in answers:
        answer["windows"] = np.flatnonzero((runs == answer["run"]) & (ends > answer["at"] - UPDATE) & (ends <= answer["at"]))
        if len(answer["windows"]) != answer["count"]:
            raise ValueError("An answer uses different windows from the CNN")
    return {"ids": [row["window_id"] for row in rows], "runs": runs, "y": np.array([int(row["tool_worn"]) for row in rows]),
            "x": {1: x, 5: recent}, "answers": answers}


def fit(name, data, left_out):
    """The candidate's seeds, trained without the pairs in left_out. The scaler sees training windows only."""
    context, build, seeds = CANDIDATES[name]
    train, models = ~np.isin(data["runs"], [run for pair in left_out for run in pair]), []
    for seed in seeds:
        model = make_pipeline(StandardScaler(), build(seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # the ANN runs a fixed 200 rounds
            models.append(model.fit(data["x"][context][train], data["y"][train]))
    return models


def predict(models, inputs):
    if hasattr(models[0][-1], "predict_proba"):
        return np.mean([model.predict_proba(inputs)[:, 1] for model in models], axis=0)
    return np.mean([1 / (1 + np.exp(-2 * model.decision_function(inputs))) for model in models], axis=0)  # 0.5 is the SVM's own boundary


def score_pair(name, data, pair, models):
    """Window scores and five-second answers for one left-out pair."""
    held = np.flatnonzero(np.isin(data["runs"], pair))
    answers = [i for i, answer in enumerate(data["answers"]) if answer["run"] in pair]
    if CANDIDATES[name][0] == 5:  # one score from the average of the last five seconds
        inputs = np.concatenate([data["x"][5][held], [data["x"][1][data["answers"][i]["windows"]].mean(axis=0) for i in answers]])
        scores = predict(models, inputs)
        return dict(zip(held, scores)), dict(zip(answers, scores[len(held):]))
    windows = dict(zip(held, predict(models, data["x"][1][held])))
    return windows, {i: np.mean([windows[w] for w in data["answers"][i]["windows"]]) for i in answers}


def metrics(actual, scores):
    actual, worn = np.asarray(actual, bool), np.asarray(scores) >= 0.5
    tn, fp, fn, tp = (int(np.sum((actual == a) & (worn == w))) for a, w in ((0, 0), (0, 1), (1, 0), (1, 1)))
    share = lambda part, whole: part / whole if whole else 0.0
    return {"macro_f1": (share(2 * tn, 2 * tn + fp + fn) + share(2 * tp, 2 * tp + fp + fn)) / 2,
            "unworn_recall": share(tn, tn + fp), "worn_recall": share(tp, tp + fn),
            "accuracy": share(tn + tp, len(actual)), "confusion_matrix": [[tn, fp], [fn, tp]]}


def answer_metrics(data, scores):
    order = sorted(scores)
    return metrics([data["answers"][i]["label"] for i in order], [scores[i] for i in order])


def compare_by_recording(data, ours, cnn, repeats=5000):
    """How much the difference in macro F1 moves when the ten recordings are drawn again."""
    rng, runs = np.random.default_rng(0), np.array([a["run"] for a in data["answers"]])
    labels, groups = np.array([a["label"] for a in data["answers"]]), {}
    for run in sorted(set(runs)):
        groups.setdefault(int(labels[runs == run][0]), []).append(np.flatnonzero(runs == run))
    gaps = []
    for _ in range(repeats):
        drawn = np.concatenate([group[i] for group in groups.values() for i in rng.integers(len(group), size=len(group))])
        gaps.append(metrics(labels[drawn], ours[drawn])["macro_f1"] - metrics(labels[drawn], cnn[drawn])["macro_f1"])
    return {"low": float(np.percentile(gaps, 2.5)), "high": float(np.percentile(gaps, 97.5)), "ours_higher": float(np.mean(np.array(gaps) > 0))}


def main():
    data = load()
    # A model without pairs A and B serves both "A left out, choose on B" and the reverse.
    outer, inner = {}, {}
    for name in CANDIDATES:
        for pair in PAIRS:
            outer[name, pair] = score_pair(name, data, pair, fit(name, data, [pair]))
        for first, second in itertools.combinations(PAIRS, 2):
            models = fit(name, data, [first, second])
            for pair, other in ((first, second), (second, first)):
                inner[name, other, pair] = score_pair(name, data, pair, models)[1]
        print("trained", name, flush=True)
    windows, answers, rounds = {}, {}, []
    for pair in PAIRS:
        choices = {name: answer_metrics(data, {i: s for other in PAIRS if other != pair for i, s in inner[name, pair, other].items()})["macro_f1"] for name in CANDIDATES}
        chosen = max(CANDIDATES, key=choices.get)  # ties go to the candidate listed first
        windows.update(outer[chosen, pair][0]); answers.update(outer[chosen, pair][1])
        rounds.append({"left_out": pair, "chosen": chosen, "scores_on_other_pairs": choices, "result": answer_metrics(data, outer[chosen, pair][1])})
    order = range(len(data["answers"]))
    labels, runs = [a["label"] for a in data["answers"]], np.array([a["run"] for a in data["answers"]])
    ours, cnn = np.array([answers[i] for i in order]), np.array([a["cnn"] for a in data["answers"]])
    saved = {row["window_id"]: float(row["worn_score"]) for row in read_csv(SAVED / "outer_predictions.csv")}
    held = sorted(windows)
    if {data["ids"][i] for i in held} != set(saved):
        raise ValueError("Our windows differ from the CNN's windows")
    actual = data["y"][held]
    report = {
        "answers": {"ours": metrics(labels, ours), "cnn": metrics(labels, cnn)},
        "windows": {"ours": metrics(actual, [windows[i] for i in held]), "cnn": metrics(actual, [saved[data["ids"][i]] for i in held])},
        "difference_in_answers_macro_f1": compare_by_recording(data, ours, cnn),
        "recordings": [{"experiment": int(run), "label": int(np.array(labels)[runs == run][0]), "answers": int(np.sum(runs == run)),
                        **{name: float(np.mean((s[runs == run] >= 0.5) == np.array(labels)[runs == run])) for name, s in (("ours", ours), ("cnn", cnn))}}
                       for run in sorted(set(runs))],
        "rounds": rounds,
        "every_candidate": {name: answer_metrics(data, {i: s for pair in PAIRS for i, s in outer[name, pair][1].items()}) for name in CANDIDATES}}
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "comparison.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    with (OUTPUT / "answers.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["experiment", "time_s", "actual", "our_score", "cnn_score"])
        writer.writerows([a["run"], a["at"] / 10, a["label"], round(float(o), 6), round(a["cnn"], 6)] for a, o in zip(data["answers"], ours))
    show(report)


def show(report):
    line = lambda name, r: print(f"{name:36s}{r['macro_f1']:8.3f}{r['unworn_recall']:9.1%}{r['worn_recall']:8.1%}  {r['confusion_matrix']}")
    for level in ("answers", "windows"):
        print(f"\n{level:36s}{'macro F1':>8s}{'unworn':>9s}{'worn':>8s}")
        line("Our model", report[level]["ours"]); line("CNN", report[level]["cnn"])
    print("\nDifference, 95% range when recordings are redrawn:", {k: round(v, 3) for k, v in report["difference_in_answers_macro_f1"].items()})
    print("\nChosen per round:", *(f"{r['left_out']}: {r['chosen']} -> {r['result']['macro_f1']:.2f}" for r in report["rounds"]), sep="\n  ")
    print("\nEach candidate alone (for information, not used to choose)")
    for name, result in report["every_candidate"].items():
        line(name, result)
    print("\nShare of answers right per recording (ours, CNN)")
    for r in report["recordings"]:
        print(f"  {r['experiment']:3d} {'worn' if r['label'] else 'unworn':7s}{r['ours']:7.0%}{r['cnn']:7.0%}")


if __name__ == "__main__":
    sys.exit(main())
