"""Compare pass-level wear estimates on unseen milling tools. Training requires --train."""
import argparse
import csv
import json
from datetime import datetime, timezone

import numpy as np

from cnn_core import Adam, ROOT, StandardScaler, read_rows
from prepare_milling import FEATURES, OUTPUT

# Edit the ANN here. Use a fixed training budget so the held-out tool never
# influences early stopping, feature scaling or training duration.
SETTINGS = {
    "hidden_neurons": 8,
    "epochs": 100,
    "batch_size": 64,
    "learning_rate": 0.003,
    "seed": 7,
}
DATA = OUTPUT / "full"
RESULTS = ROOT / "Results" / "milling_ann"
TIME = "cumulated_tool_contact_time"


def load_passes():
    rows = read_rows(DATA / "passes.csv")
    audit = read_rows(DATA / "audit.csv")
    if len(audit) != 6418 or len({r["filename"] for r in audit}) != len(audit):
        raise ValueError("Incomplete or duplicate audit entries. Run prepare_milling.py --all.")
    kept = {r["filename"] for r in audit if r["status"] == "kept"}
    if len(rows) != len(kept) or {r["filename"] for r in rows} != kept:
        raise ValueError("Prepared passes do not match the audit.")
    if len({(r["tool"], r["run"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate tool/run pair.")

    # Filenames encode wear. IDs are for grouping and reporting only.
    tools = np.array([int(r["tool"]) for r in rows])
    sensors = np.array([[float(r[name]) for name in FEATURES] for r in rows])
    time = np.array([float(r[TIME]) for r in rows])
    wear = np.array([float(r["wear"]) for r in rows])
    if set(tools) != set(range(1, 10)) or sensors.shape != (len(rows), 16):
        raise ValueError("Expected all nine tools and 16 sensor features.")
    if not np.isfinite(sensors).all() or not np.isfinite(time).all() or not np.isfinite(wear).all():
        raise ValueError("Check input data for missing or infinite values.")
    return rows, tools, sensors, time, wear


def fit_ann(x, wear):
    rng = np.random.default_rng(SETTINGS["seed"])
    hidden = SETTINGS["hidden_neurons"]
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0, np.sqrt(1 / hidden), hidden)
    b2 = np.zeros(1)
    params = [w1, b1, w2, b2]
    optimizer = Adam(params, rate=SETTINGS["learning_rate"])

    # Learn standardized wear, then convert predictions back to micrometres.
    center, scale = wear.mean(), wear.std()
    if scale == 0:
        raise ValueError("Training wear is constant.")
    target = (wear - center) / scale
    batch = SETTINGS["batch_size"]
    for _ in range(SETTINGS["epochs"]):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            ids = order[start:start + batch]
            inputs = x[ids]
            activation = np.maximum(0, inputs @ w1 + b1)
            prediction = activation @ w2 + b2
            # Derivative of mean squared error through the linear output and ReLU.
            error = 2 * (prediction - target[ids]) / len(ids)
            back = error[:, None] * w2 * (activation > 0)
            gradients = [inputs.T @ back, back.sum(axis=0),
                         activation.T @ error, error.sum(keepdims=True)]
            optimizer.update(params, gradients)
    return w1, b1, w2, b2, center, scale


def predict_ann(train_inputs, train_wear, held_inputs):
    scaler = StandardScaler().fit(train_inputs)
    w1, b1, w2, b2, center, scale = fit_ann(scaler.transform(train_inputs), train_wear)
    hidden = np.maximum(0, scaler.transform(held_inputs) @ w1 + b1)
    return (hidden @ w2 + b2) * scale + center


def compare(rows, tools, sensors, time, wear):
    ann = np.empty_like(wear)
    baseline = np.empty_like(wear)
    results = []
    print("Held tool   Passes   Time MAE (um)   ANN MAE (um)")
    for tool in np.unique(tools):
        held = tools == tool
        train = ~held
        # A straight line fitted only to the eight training tools.
        slope, intercept = np.polyfit(time[train], wear[train], 1)
        baseline[held] = slope * time[held] + intercept

        ann[held] = predict_ann(sensors[train], wear[train], sensors[held])
        time_error = float(np.abs(baseline[held] - wear[held]).mean())
        ann_error = float(np.abs(ann[held] - wear[held]).mean())
        print(f"{tool:9d} {held.sum():8d} {time_error:15.2f} {ann_error:14.2f}", flush=True)
        results.append(dict(tool=int(tool), passes=int(held.sum()),
                            time_mae_um=time_error, ann_mae_um=ann_error))

    summary = {
        "equal_tool_mae_um": {key: float(np.mean([r[key] for r in results]))
                              for key in ("time_mae_um", "ann_mae_um")},
        "all_passes_mae_um": {"time_mae_um": float(np.abs(baseline - wear).mean()),
                              "ann_mae_um": float(np.abs(ann - wear).mean())},
        "tools_where_ann_wins": sum(r["ann_mae_um"] < r["time_mae_um"] for r in results),
    }
    report = dict(settings=SETTINGS, features=FEATURES, baseline_input=TIME,
                  evaluation="Leave one tool out; machines may repeat across folds",
                  per_tool=results, summary=summary)
    folder = RESULTS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["machine", "tool", "run", "wear_um", "time_prediction_um", "ann_prediction_um"])
        for i, row in enumerate(rows):
            writer.writerow([row["machine"], row["tool"], row["run"], wear[i], baseline[i], ann[i]])
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train and compare on nine held-out tools")
    args = parser.parse_args()
    data = load_passes()
    print(f"{len(data[0])} passes, {len(np.unique(data[1]))} tools, {len(FEATURES)} inputs.")
    if args.train:
        compare(*data)
    else:
        print("Data checked. Add --train to start the comparison.")
