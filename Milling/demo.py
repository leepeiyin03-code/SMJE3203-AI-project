"""Run both demo ensembles and check the bundled Tool 1 example."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Program"))

from milling_ann_monitor import AnnMonitor
from replay_milling_cnn import ToolMonitor
from save_milling_cnn import predict_file
from train_milling_cnn import TIME, pass_history

MODELS = HERE / "models"


def main():
    ann = AnnMonitor(MODELS / "ann17/all_tools.npz")
    cnn = ToolMonitor(MODELS / "cnn/all_tools.npz")
    with np.load(HERE / "example.npz", allow_pickle=False) as sample:
        rows = [{name: sample[name][i] for name in ann.inputs} for i in range(5)]
        series = {name: [sample[f"{name}_{i}"] for i in range(5)] for name in ("sensor", "machine")}
    print("Demo fits on training data. Wear estimates in micrometres.")
    for i, row in enumerate(rows):
        result = ann.predict_pass("installation-1", row)
        frames = {name: values[i] for name, values in series.items()}
        estimate, active, started = cnn.predict_pass("installation-1", row[TIME], frames)
        print(f"Pass {i + 1}: ANN {result['wear_um']:.2f} advisory={result['advisory_active']}, "
              f"CNN {estimate:.2f} advisory={active}")

    # The independent check uses Tool 1 models that excluded that tool from fitting.
    with (HERE / "evaluation/passes.csv").open(newline="", encoding="utf-8") as stream:
        reference = [r for r in csv.DictReader(stream) if int(r["tool"]) == 1][:5]
    held = AnnMonitor(MODELS / "ann17/held_tool_1.npz")
    scores = [held.predict_pass(1, row)["wear_um"] for row in rows]
    np.testing.assert_allclose(scores, [float(r["ann_um"]) for r in reference], atol=1e-6, rtol=0)
    times = [row[TIME] for row in rows]
    for name, field, history in (("cnn", "cnn_um", None), ("five_pass", "five_pass_um", pass_history(reference, 5))):
        scores = predict_file(MODELS / name / "held_tool_1.npz", series, times, history=history)
        np.testing.assert_allclose(scores, [float(r[field]) for r in reference], atol=1e-6, rtol=0)
    print("Verified ANN, single-pass CNN and five-pass CNN against five held-out passes.")


if __name__ == "__main__":
    main()
