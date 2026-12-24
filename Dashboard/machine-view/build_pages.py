"""Build the machine view and model sheet as two self-contained HTML files.

Reads the saved ANN results in Results/dashboard-data.json, so every number on the pages
comes from the trained model. Needs NumPy. Run it again after retraining:

    python Dashboard/machine-view/build_pages.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "Results" / "dashboard-data.json"
LIBRARY_TAG = '<script src="../vendor/three.min.js"></script>'
SIGNAL_NAMES = {"X1": "X motor", "Y1": "Y motor", "S1": "Spindle",
                "CurrentFeedback": "current feedback", "OutputCurrent": "output current", "OutputPower": "output power"}


def predict(model, values):
    scaled = (values - np.array(model["mean"])) / np.array(model["scale"])
    runs = []
    for member in model["members"]:
        (w1, w2), (b1, b2) = map(lambda key: [np.array(part) for part in member[key]], ("coefs", "intercepts"))
        runs.append(1 / (1 + np.exp(-(np.maximum(scaled @ w1 + b1, 0) @ w2 + b2).ravel())))
    return np.mean(runs, axis=0)


def macro_f1(actual, worn):
    scores = []
    for label in (0, 1):
        hit = np.sum((actual == label) & (worn == label))
        scores.append(2 * hit / (np.sum(actual == label) + np.sum(worn == label)))
    return float(np.mean(scores))


def signal_importance(data, repeats=50):
    """Average drop in validation macro F1 when all statistics of one signal are shuffled together."""
    model, windows = data["model"], [w for w in data["windows"] if w["split"] == "validation"]
    values, actual = np.array([w["features"] for w in windows]), np.array([w["label"] for w in windows])
    base, rng = macro_f1(actual, predict(model, values) >= model["threshold"]), np.random.default_rng(0)
    groups = {}
    for index, name in enumerate(model["features"]):
        groups.setdefault(name.split("__")[0], []).append(index)
    result = []
    for signal, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = values.copy()
            shuffled[:, columns] = values[rng.permutation(len(values))][:, columns]
            drops.append(base - macro_f1(actual, predict(model, shuffled) >= model["threshold"]))
        axis, kind = signal.split("_")
        result.append([f"{SIGNAL_NAMES[axis]}, {SIGNAL_NAMES[kind]}", round(float(np.mean(drops)), 4)])
    return sorted(result, key=lambda item: -item[1])


def page_data(data):
    current = data["model"]["features"].index("S1_CurrentFeedback__rms")
    saved = np.array([w["probability"] for w in data["windows"]])
    if np.abs(predict(data["model"], np.array([w["features"] for w in data["windows"]])) - saved).max() > 1e-9:
        raise ValueError("Saved predictions do not match the saved model")
    experiments = {}
    for w in data["windows"]:
        entry = experiments.setdefault(w["experiment_id"], {"id": w["experiment_id"], "label": w["label"], "split": w["split"], "windows": []})
        entry["windows"].append([w["start_sample"], round(w["probability"], 4), round(w["features"][current], 2), w["stage"]])
    curve = data["curves"][0]
    return {"threshold": data["model"]["threshold"],
            "test": {"ann": data["selected"]["metrics"]["test"], "baseline": data["baseline"]["metrics"]["test"],
                     "experiments": data["data_summary"]["split_experiments"]["test"]},
            "curve": {"best_epoch": curve["best_epoch"],
                      "history": [[round(h["train_loss"], 4), round(h["validation_loss"], 4)] for h in curve["history"]]},
            "importance": signal_importance(data),
            "experiments": [experiments[key] for key in sorted(experiments)]}


def fill(html, placeholder, value):
    if html.count(placeholder) != 1:
        raise ValueError(f"{placeholder} should appear exactly once")
    return html.replace(placeholder, value)


def main():
    results = json.dumps(page_data(json.loads(RESULTS.read_text(encoding="utf-8"))), separators=(",", ":"))
    library = (HERE / "vendor" / "three.min.js").read_text(encoding="utf-8")
    mill = (HERE / "vendor" / "mill_mesh.json").read_text(encoding="utf-8").strip()
    for name in ("machine_twin.html", "dashboard.html"):
        html = fill((HERE / "src" / name).read_text(encoding="utf-8"), "/*RESULTS_JSON*/null", results)
        if name == "machine_twin.html":
            html = fill(html, "/*MILL_JSON*/null", mill)
            html = fill(html, LIBRARY_TAG, "<script>\n" + library + "\n</script>")
        (HERE / name).write_text(html, encoding="utf-8", newline="\n")
        print("wrote", name)


if __name__ == "__main__":
    main()
