"""Average the team's CNN with one fixed ANN, on the same left-out recordings.

    python Our_model/combine_models.py

Rules, fixed before this pair was scored:
- The two worn probabilities are averaged 50/50. Neither model is changed.
- The ANN is always "ANN, 5 s average", trained without the pair it is scored on.
- The main result averages the last 30 s. Other times only show how stable that is.
- Experiments 10, 17 and 18 (final test) are never opened.
"""
import json

import numpy as np

import train_our_model as base
from improve_our_model import longer
from train_our_model import PAIRS, compare_by_recording, metrics

ANN, MAIN, TIMES = "ANN, 5 s average", 30, (5, 15, 30, 45, 60, 120)


def main():
    data = base.load()
    labels, runs, cnn = (np.array([a[key] for a in data["answers"]]) for key in ("label", "run", "cnn"))
    ann = np.zeros(len(labels))
    for pair in PAIRS:
        for i, score in base.score_pair(ANN, data, pair, base.fit(ANN, data, [pair]))[1].items():
            ann[i] = score
    models = {"CNN": cnn, "ANN": ann, "Combined": (cnn + ann) / 2}
    report = {"main_seconds": MAIN, "scores": {name: {str(s): metrics(labels, longer(data, v, s)) for s in TIMES} for name, v in models.items()},
              "combined_minus_cnn": {str(s): compare_by_recording(data, longer(data, models["Combined"], s), longer(data, cnn, s)) for s in (5, MAIN)},
              "right_per_recording": {int(r): {name: int(np.sum(((longer(data, v, MAIN) >= 0.5) == labels)[runs == r])) for name, v in models.items()} | {"answers": int(np.sum(runs == r))} for r in sorted(set(runs))}}
    (base.OUTPUT / "combined.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{'macro F1':10s}" + "".join(f"{s:>7d}s" for s in TIMES))
    for name, r in report["scores"].items():
        print(f"{name:10s}" + "".join(f"{r[str(s)]['macro_f1']:8.3f}" for s in TIMES))
    for s in (5, MAIN):
        for name, r in report["scores"].items():
            m = r[str(s)]; print(s, name, f"accuracy {m['accuracy']:.1%} unworn {m['unworn_recall']:.1%} worn {m['worn_recall']:.1%}", m["confusion_matrix"])
        print("  combined minus CNN, 95% range", {k: round(v, 3) for k, v in report["combined_minus_cnn"][str(s)].items()})
    print(report["right_per_recording"])


if __name__ == "__main__":
    main()
