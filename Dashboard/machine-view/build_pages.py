"""Build the live demo and the model sheet as two self-contained HTML files.

Reads the five saved CNNs and their results from Results/original_cnn/reference, and the
recordings from Dataset/cleaned_10. Nothing is trained here. Needs NumPy.

    python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
    python Dashboard/machine-view/build_pages.py

The build stops if the pages would disagree with the saved predictions or scores.
"""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = ROOT / "Results" / "original_cnn" / "reference"
HISTORY = ROOT / "Results" / "experiment_history.json"
CLEANED = ROOT / "Dataset" / "cleaned_10"
LIBRARY_TAG = '<script src="../vendor/three.min.js"></script>'
PLACES = ["X1_ActualPosition", "Y1_ActualPosition", "Z1_ActualPosition", "S1_ActualVelocity"]
WINDOW, UPDATE = 10, 50  # readings in one window, and between two answers (5 seconds)
FIRST_SIGNAL = 2 + len(PLACES)
NAMES = {"X1": "X motor", "Y1": "Y motor", "S1": "Spindle",
         "CurrentFeedback": "current feedback", "OutputCurrent": "output current", "OutputPower": "output power"}
NOT_SCORED = {9: "All five models were trained on it.", 10: "It is kept for the final test.",
              17: "It is kept for the final test.", 18: "It is kept for the final test."}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def signal_name(signal):
    axis, kind = signal.split("_")
    return f"{NAMES[axis]}, {NAMES[kind]}"


def predict(fold, windows):
    """Same steps as TemporalCNN.predict: convolution, ReLU, average over time, sigmoid."""
    x = (windows - np.array(fold["mean"])) / np.array(fold["scale"])
    scores = []
    for kernels, bias, weights, last in ([np.array(part) for part in member] for member in fold["members"]):
        size = len(kernels)
        patches = np.stack([x[:, i:i + size] for i in range(x.shape[1] - size + 1)], axis=1)
        hidden = np.maximum(np.einsum("btkc,kcf->btf", patches, kernels) + bias, 0).mean(axis=1)
        scores.append(1 / (1 + np.exp(-(hidden @ weights + last).ravel())))
    return np.mean(scores, axis=0)


def metrics(actual, worn):
    actual, worn = np.asarray(actual, bool), np.asarray(worn, bool)
    tn, fp, fn, tp = (int(np.sum((actual == a) & (worn == w))) for a, w in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return {"confusion_matrix": [[tn, fp], [fn, tp]], "count": len(actual),
            "unworn_recall": tn / (tn + fp), "worn_recall": tp / (tp + fn),
            "macro_f1": (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2}


def check(name, ours, saved):
    if not np.allclose(ours, saved, rtol=0, atol=1e-9):
        raise ValueError(f"{name} do not match the saved results")


def load_folds(signals):
    folds = []
    for path in sorted(REFERENCE.glob("temporal_cnn_pair*.json")):
        saved = read_json(path)
        if saved["feature_order"] != signals:
            raise ValueError(f"Signal order differs in {path.name}")
        folds.append({"pair": saved["held_pair"], "epochs": saved["epochs"], "trained_on": saved["training_experiments"],
                      "mean": saved["scaler_mean"], "scale": saved["scaler_scale"], "members": saved["members"]})
    return sorted(folds, key=lambda fold: fold["pair"])


def load_runs(signals, folds):
    """Clean readings, saved windows and five-second answers of every recording."""
    held = {number: index for index, fold in enumerate(folds) for number in fold["pair"]}
    runs = {}
    for row in read_csv(CLEANED / "cleaned_readings.csv"):
        number = int(row["experiment_id"])
        run = runs.setdefault(number, {
            "id": number, "label": int(row["tool_worn"]), "feedrate": float(row["feedrate"]),
            "pressure": float(row["clamp_pressure"]), "fold": held.get(number), "rows": []})
        run["rows"].append([int(row["sample_index"]), row["machining_process"], *(float(row[name]) for name in PLACES + signals)])
    for number, run in runs.items():
        run["samples"] = len(read_csv(ROOT / "Dataset" / f"experiment_{number:02d}.csv"))
        run["windows"] = []
    for row in read_csv(CLEANED / "window_features.csv"):
        runs[int(row["experiment_id"])]["windows"].append((int(row["start_sample"]), row["machining_process"], row["window_id"]))
    return runs


def score_runs(runs, folds):
    saved = {row["window_id"]: float(row["worn_score"]) for row in read_csv(REFERENCE / "outer_predictions.csv")}
    updates = {(int(row["experiment_id"]), round(float(row["tick_seconds"]) * 10)): float(row["original_cnn_score"])
               for row in read_csv(REFERENCE / "five_second_updates.csv")
               if row["active_within_recording"] == "True" and int(row["count"])}
    found = 0
    for run in runs.values():
        if run["fold"] is None:
            continue
        rows = {row[0]: row[FIRST_SIGNAL:] for row in run["rows"]}
        run["inputs"] = np.array([[rows[start + i] for i in range(WINDOW)] for start, _, _ in run["windows"]])
        run["scores"] = predict(folds[run["fold"]], run["inputs"])
        check(f"Window scores of experiment {run['id']}", run["scores"], [saved[name] for _, _, name in run["windows"]])
        ends = np.array([start + WINDOW - 1 for start, _, _ in run["windows"]])
        run["updates"] = []
        for at in range(UPDATE, run["samples"], UPDATE):
            recent = run["scores"][(ends > at - UPDATE) & (ends <= at)]
            if len(recent):
                run["updates"].append((at, float(recent.mean()), len(recent)))
                check(f"Answer at {at / 10:g} s in experiment {run['id']}", recent.mean(), updates[run["id"], at])
        found += len(run["updates"])
    if found != len(updates) or sum(len(run.get("scores", ())) for run in runs.values()) != len(saved):
        raise ValueError("The number of windows or answers differs from the saved results")


def normal_power(runs, column):
    """One-second average spindle power of every unworn recording. The page turns it into a normal range."""
    return [{"id": run["id"], "feedrate": run["feedrate"],
             "power": [round(float(v), 6) for v in run["inputs"][:, :, column].mean(axis=1)]}
            for run in runs.values() if run["fold"] is not None and not run["label"]]


def fingerprint(run, column):
    """Recognises a recording when its raw file is opened in the page."""
    total = 0.0
    for row in run["rows"]:
        total += row[FIRST_SIGNAL + column]
    return f"{len(run['rows'])}|{run['rows'][0][0]}|{run['rows'][-1][0]}|{total:.6f}"


def machine_data(runs, folds, signals, threshold):
    scored = [runs[number] for number in sorted(runs) if runs[number]["fold"] is not None]
    power = signals.index("S1_OutputPower")
    places = np.array([row[2:5] for run in scored for row in run["rows"]])
    return {"threshold": threshold, "min_spindle_velocity": read_json(CLEANED / "feature_manifest.json")["min_spindle_velocity"],
            "signals": signals, "signal_names": {signal: signal_name(signal) for signal in signals},
            "folds": [{key: fold[key] for key in ("pair", "mean", "scale", "members")} for fold in folds],
            "normal": normal_power(runs, power),
            "position_limits": [[float(a), float(b)] for a, b in zip(places.min(0), places.max(0))],
            "known": {fingerprint(run, power): {"id": run["id"], "why": NOT_SCORED.get(run["id"])} for run in runs.values()},
            "runs": [{key: run[key] for key in ("id", "label", "feedrate", "pressure", "fold", "samples", "rows")} for run in scored]}


def signal_importance(scored, folds, signals, threshold, repeats=30):
    """Average drop in window macro F1 when one signal is swapped between left-out windows."""
    rng = np.random.default_rng(0)
    groups = [(fold, np.concatenate([run["inputs"] for run in scored if run["fold"] == index]),
               np.concatenate([[run["label"]] * len(run["scores"]) for run in scored if run["fold"] == index]))
              for index, fold in enumerate(folds)]
    actual = np.concatenate([labels for _, _, labels in groups])
    measure = lambda inputs: metrics(actual, np.concatenate([predict(group[0], x) for group, x in zip(groups, inputs)]) >= threshold)["macro_f1"]
    base, result = measure([x for _, x, _ in groups]), []
    for column, signal in enumerate(signals):
        drops = []
        for _ in range(repeats):
            swapped = [x.copy() for _, x, _ in groups]
            for x in swapped:
                x[:, :, column] = x[rng.permutation(len(x)), :, column]
            drops.append(base - measure(swapped))
        result.append([signal_name(signal), round(statistics.fmean(drops), 4)])
    return sorted(result, key=lambda item: -item[1])


def sheet_data(runs, folds, signals, threshold, comparison):
    scored = [runs[number] for number in sorted(runs) if runs[number]["fold"] is not None]
    windows = metrics([run["label"] for run in scored for _ in run["scores"]], [s >= threshold for run in scored for s in run["scores"]])
    updates = metrics([run["label"] for run in scored for _ in run["updates"]], [u[1] >= threshold for run in scored for u in run["updates"]])
    saved = {"windows": comparison["models"]["temporal_cnn"]["aggregate"], "updates": read_json(REFERENCE / "five_second_metrics.json")["metrics"]}
    for name, ours in (("windows", windows), ("updates", updates)):
        check(f"Scores for {name}", ours["confusion_matrix"], saved[name]["confusion_matrix"])
        check(f"Scores for {name}", ours["macro_f1"], saved[name]["macro_f1"])
    # The two ANNs were tested in the same saved run, on the same windows as this CNN.
    stamp = comparison["preserved_from"].split("/")[1].split(";")[0]
    tests = [e for e in read_json(HISTORY)["experiments"] if e["source"].startswith("Results/three_model_grouped/") and "statistical_ann" in e.get("models", {})]
    [same_run] = [e for e in tests if stamp in e["source"]]
    [longer] = [e for e in tests if e["models"]["statistical_ann"]["aggregate"]["windows"] == 372]  # the same test with two-second windows
    if same_run["models"]["temporal_cnn"]["aggregate"]["confusion_matrix"] != windows["confusion_matrix"]:
        raise ValueError("The saved comparison is from a different CNN")
    titles = {"temporal_cnn": "CNN, used here", "stage_aware_ann": "ANN with cutting stage", "statistical_ann": "ANN"}
    fold_rows = []
    for index, fold in enumerate(folds):
        pair = [run for run in scored if run["fold"] == index]
        result = metrics([run["label"] for run in pair for _ in run["scores"]], [s >= threshold for run in pair for s in run["scores"]])
        fold_rows.append({"pair": fold["pair"], "epochs": fold["epochs"], "trained_on": len(fold["trained_on"]), **result})
    return {"threshold": threshold, "scores": {"updates": updates, "windows": windows}, "coverage": read_json(REFERENCE / "five_second_metrics.json")["coverage"],
            "models": [{"name": titles[key], **{k: same_run["models"][key]["aggregate"][k] for k in ("macro_f1", "unworn_recall", "worn_recall")}} for key in titles],
            "two_seconds": {key: longer["models"][key]["aggregate"]["macro_f1"] for key in ("temporal_cnn", "statistical_ann")},
            "folds": fold_rows, "importance": signal_importance(scored, folds, signals, threshold),
            "all_windows": {number: len(runs[number]["windows"]) for number in sorted(runs)},
            "runs": [{**{key: run[key] for key in ("id", "label", "feedrate", "pressure")},
                      "windows": [[start, round(float(score), 6), stage] for (start, stage, _), score in zip(run["windows"], run["scores"])],
                      "updates": [[at, round(score, 6), count] for at, score, count in run["updates"]]} for run in scored]}


def fill(html, placeholder, value):
    if html.count(placeholder) != 1:
        raise ValueError(f"{placeholder} should appear exactly once")
    return html.replace(placeholder, value)


def main():
    comparison = read_json(REFERENCE / "comparison.json")
    signals, threshold = comparison["raw_signal_order"], comparison["settings"]["threshold"]
    folds = load_folds(signals)
    runs = load_runs(signals, folds)
    score_runs(runs, folds)
    pages = {"machine_twin.html": machine_data(runs, folds, signals, threshold),
             "dashboard.html": sheet_data(runs, folds, signals, threshold, comparison)}
    library = (HERE / "vendor" / "three.min.js").read_text(encoding="utf-8")
    mill = (HERE / "vendor" / "mill_mesh.json").read_text(encoding="utf-8").strip()
    for name, content in pages.items():
        html = fill((HERE / "src" / name).read_text(encoding="utf-8"), "/*RESULTS_JSON*/null", json.dumps(content, separators=(",", ":")))
        if name == "machine_twin.html":
            html = fill(html, "/*MILL_JSON*/null", mill)
            html = fill(html, LIBRARY_TAG, "<script>\n" + library + "\n</script>")
        (HERE / name).write_text(html, encoding="utf-8", newline="\n")
        print("wrote", name, f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
