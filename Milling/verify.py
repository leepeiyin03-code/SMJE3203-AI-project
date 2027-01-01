"""Verify out-of-fold predictions against the prepared milling data. No fitting."""
import csv
import numpy as np

from demo import HERE, MODELS, pass_history, predict_file
from compare_milling_hold import key, replay
from train_milling_cnn import load_passes, load_sequences
from save_milling_ann import predict_file as predict_ann


def main():
    rows, tools, sensors, clock, wear = load_passes()
    sequences = load_sequences(rows)
    with (HERE / "evaluation/passes.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    if list(map(key, rows)) != list(map(key, saved)):
        raise ValueError("Prepared passes and replay keys disagree")
    np.testing.assert_array_equal([float(r["wear_um"]) for r in saved], wear)
    np.testing.assert_array_equal([float(r["contact_s"]) for r in saved], clock)
    features = np.column_stack((sensors, clock))
    for tool in np.unique(tools):
        ids = np.flatnonzero(tools == tool)
        segment = [dict(saved[i], contact_s=float(clock[i])) for i in ids]
        for model, field, length in (("ann17", "ann_um", 1), ("cnn", "cnn_um", 1),
                                     ("five_pass", "five_pass_um", 5)):
            path = MODELS / model / f"held_tool_{tool}.npz"
            with np.load(path, allow_pickle=False) as data:
                if int(data["held_tool"]) != tool:
                    raise ValueError(f"Incorrect fold: {path}")
            expected = [float(r[field]) for r in segment]
            if model == "ann17":
                values = predict_ann(path, features[ids]).reshape(-1)
            else:
                signals = {name: [series[i] for i in ids] for name, series in sequences.items()}
                history = pass_history(segment, length) if length > 1 else None
                values = predict_file(path, signals, clock[ids], history=history)
            np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)
        print(f"Tool {tool}: verified {len(ids)} passes", flush=True)
    for name in ("ann", "cnn", "five_pass"):
        misses = early = high = 0
        for tool in np.unique(tools):
            segment = [dict(saved[i], contact_s=float(clock[i])) for i in np.flatnonzero(tools == tool)]
            replay(segment, name, 120, trigger=115)
            for row in segment:
                actual = float(row["wear_um"]) >= 120
                active = bool(row[name + "_held"])
                high += int(actual)
                misses += int(actual and not active)
                early += int(active and not actual)
        tp = high - misses
        print(f"{name}: missed {misses}, early {early}, accuracy {100*(1-(misses+early)/len(rows)):.3f}%, "
              f"recall {100*tp/high:.3f}%, high-wear F1 {200*tp/(2*tp+misses+early):.3f}%")


if __name__ == "__main__":
    main()
