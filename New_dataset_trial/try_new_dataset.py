"""Trial: can an ANN tell worn from unworn tools in the 2025 CNC Milling Process dataset?

Data: Piecuch and Zabinski, https://doi.org/10.6084/m9.figshare.28589216 (CC BY 4.0).

Rules, fixed before any score was seen:
- Worn = last 30% of a tool's life (CycleToFailureNormalized <= 0.30).
- Leave one tool out. Tool 11 is excluded because it broke in its first cycle.
- The first three cycles of each tool are its "normal" and are never scored.
- Cycle numbers, sample numbers and cutting settings are not model inputs.
- Main test: ANN on current signals, relative to the tool's first three cycles.
"""
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
WORN, NORMAL_CYCLES, MAIN = 0.30, 3, "ANN, current, from normal"
warnings.filterwarnings("ignore")  # the ANN runs a fixed 200 rounds, as in our own model


def ann(seed):
    return MLPClassifier((16,), alpha=1.0, batch_size=64, max_iter=200, n_iter_no_change=200, random_state=seed)


def load():
    with (HERE / "data" / "FeatureAndMetadata_Milling.csv").open(encoding="utf-8-sig", newline="") as source:
        _, names, *rows = csv.reader(source, delimiter=";")
    number = lambda text: float(text.replace(",", "."))
    column = lambda name: np.array([number(row[names.index(name)]) for row in rows])
    tool, cycle, left, life = column("TollIndex"), column("NumberOfCycle"), column("CycleToFailure"), column("CycleToFailureNormalized")
    features = names[:names.index("FileName")]
    x = np.array([[number(row[i]) for i in range(len(features))] for row in rows])
    keep = tool != 11
    return features, x[keep], tool[keep].astype(int), cycle[keep], left[keep], life[keep]


def metrics(actual, worn):
    actual, worn = np.asarray(actual, bool), np.asarray(worn, bool)
    tn, fp, fn, tp = (int(np.sum((actual == a) & (worn == w))) for a, w in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return {"macro_f1": tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn), "unworn_recall": tn / (tn + fp),
            "worn_recall": tp / (tp + fn), "confusion_matrix": [[tn, fp], [fn, tp]]}


def main():
    features, x, tool, cycle, left, life = load()
    order = np.zeros(len(tool), int)  # position in the tool's life, counted from the failure backwards
    for t in set(tool):
        order[tool == t] = left[tool == t].max() - left[tool == t]
    scored, y = order >= NORMAL_CYCLES, (life <= WORN).astype(int)
    relative = np.empty_like(x)
    for t in set(tool):
        relative[tool == t] = x[tool == t] - x[(tool == t) & (order < NORMAL_CYCLES)].mean(axis=0)
    current = np.array([name.startswith("Current") for name in features])
    print(f"{len(features)} features ({current.sum()} current), {scored.sum()} scored cycles, {len(set(tool))} tools, {y[scored].mean():.0%} worn")
    tests = {MAIN: (relative[:, current], ann, (7, 21, 42)), "ANN, current, raw": (x[:, current], ann, (7, 21, 42)),
             "ANN, all signals, from normal": (relative, ann, (7, 21, 42)),
             "Logistic, current, from normal": (relative[:, current], lambda seed: LogisticRegression(C=0.1, max_iter=3000), (0,))}
    result = {name: np.zeros(len(y)) for name in [*tests, "No sensors: fixed cycle limit"]}
    for t in sorted(set(tool)):
        train, held = scored & (tool != t), scored & (tool == t)
        for name, (inputs, build, seeds) in tests.items():
            result[name][held] = np.mean([make_pipeline(StandardScaler(), build(s)).fit(inputs[train], y[train]).predict_proba(inputs[held])[:, 1] for s in seeds], axis=0)
        limit = max(range(3, 150), key=lambda c: metrics(y[train], order[train] >= c)["macro_f1"])
        result["No sensors: fixed cycle limit"][held] = order[held] >= limit
    report = {name: metrics(y[scored], s[scored] >= 0.5) for name, s in result.items()}
    for name, r in report.items():
        print(f"{name:34s} macro F1 {r['macro_f1']:.3f}  unworn {r['unworn_recall']:.0%}  worn {r['worn_recall']:.0%}  {r['confusion_matrix']}")
    shuffled = []  # what the main test scores when labels carry no information
    rng, inputs = np.random.default_rng(0), relative[:, current]
    s = np.zeros(len(y)); fake = y.copy()
    for t in set(tool):
        fake[tool == t] = rng.permutation(y[tool == t])
    for t in sorted(set(tool)):
        train, held = scored & (tool != t), scored & (tool == t)
        s[held] = make_pipeline(StandardScaler(), ann(7)).fit(inputs[train], fake[train]).predict_proba(inputs[held])[:, 1]
    print(f"{'Check: shuffled labels':34s} macro F1 {metrics(y[scored], s[scored] >= 0.5)['macro_f1']:.3f}")
    print("\nPer tool, main test: tool, cycles, macro F1, unworn found, worn found, average score early / middle / late")
    per_tool = {}
    for t in sorted(set(tool)):
        k, p = scored & (tool == t), result[MAIN]
        r = per_tool[str(t)] = metrics(y[k], p[k] >= 0.5)
        thirds = [p[k & (life > a) & (life <= b)].mean() for a, b in ((0.65, 1), (0.3, 0.65), (-1, 0.3))]
        print(f"{t:4d}{k.sum():5d}{r['macro_f1']:7.2f}{r['unworn_recall']:7.0%}{r['worn_recall']:7.0%}   " + " / ".join(f"{v:.2f}" for v in thirds))
    (HERE / "results.json").write_text(json.dumps({"overall": report, "main": MAIN, "per_tool": per_tool}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
