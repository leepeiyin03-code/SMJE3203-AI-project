"""Estimate milling wear from within-pass sequences. Training requires --train."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import numpy as np

from cnn_core import Adam, StandardScaler, read_rows
from compare_milling_accuracy import measure, tool_metrics
from compare_milling_hold import HOLD_SECONDS, key
from ensemble_milling_ann import INSPECTION_UM, SEEDS
from prepare_milling_cnn import CACHE, load_sequences, schema
from train_milling_ann import DATA, ROOT, SETTINGS as ANN_SETTINGS, TIME, load_passes

# Freeze the budget before seeing held-out predictions. Each example is one pass.
SETTINGS = {
    "filters": 4,          # Per clock: four force filters and four torque filters.
    "kernel_frames": 3,    # Three consecutive 20 ms frames.
    "hidden": 8,
    "epochs": 100,
    "batch_size": 64,
    "learning_rate": 0.003,
}
OUTPUT = ROOT / "Results" / "milling_cnn"
ANN_RESULTS = ROOT / "Results" / "milling_accuracy"


def make_patches(sequences, training, width):
    """Fit channel statistics on training frames. Pad only after forming valid patches."""
    scaler = StandardScaler().fit(np.concatenate([sequences[i] for i in training]))
    lengths = np.array([len(x) - width + 1 for x in sequences])
    if (lengths <= 0).any():
        raise ValueError("Pass shorter than one convolution kernel")
    depth = width * len(scaler.mean_)
    patches = np.zeros((len(sequences), lengths.max(), depth), dtype=np.float32)
    for i, seq in enumerate(sequences):
        x = scaler.transform(seq)
        windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)
        patches[i, :lengths[i]] = windows.transpose(0, 2, 1).reshape(len(windows), depth)
    valid = np.arange(lengths.max())[None, :] < lengths[:, None]
    return (patches, valid), scaler


def prepare_fold(sequences, time, train):
    branches, scaling = {}, {}
    for name, series in sequences.items():
        branches[name], scaler = make_patches(series, train, SETTINGS["kernel_frames"])
        scaling[name + "_mean"] = scaler.mean_
        scaling[name + "_scale"] = scaler.scale_
    if time is None:
        # A constant zero keeps the seed initialization and batch order identical.
        return branches, np.zeros((len(next(iter(sequences.values()))), 1)), scaling
    clock = StandardScaler().fit(time[train, None])
    scaling.update(time_mean=clock.mean_, time_scale=clock.scale_)
    return branches, clock.transform(time[:, None]), scaling


def pass_history(rows, length):
    """Oldest to newest, repeating the first available pass at the start of a tool."""
    if length < 1:
        raise ValueError("History must include the current pass")
    history = np.empty((len(rows), length), dtype=int)
    recent = []
    previous = None
    for i, row in enumerate(rows):
        current = key(row)
        if previous is None or current[:2] != previous[:2]:
            recent = [i] * length
        elif current[2] <= previous[2]:
            raise ValueError("Passes must be in increasing run order")
        elif current[2] != previous[2] + 1:
            recent = [i] * length
        else:
            recent = recent[1:] + [i]
        history[i] = recent
        previous = current
    return history


def initialize(branches, rng, history_length=1):
    params = {}

    def layer(name, channels, units, gain):
        params[name + "_w"] = rng.normal(0, np.sqrt(gain / channels), (channels, units))
        params[name + "_b"] = np.zeros(units)
    for name, (patches, _) in branches.items():
        layer(name, patches.shape[-1], SETTINGS["filters"], 2)
    layer("hidden", len(branches) * SETTINGS["filters"] * history_length + 1, SETTINGS["hidden"], 2)
    layer("output", SETTINGS["hidden"], 1, 1)
    return params


def forward(params, branches, time, ids, history=None):
    """Independent valid 1D convolutions, ReLU, masked temporal mean, then regression."""
    pooled, cache = [], {}
    # Overlapping histories share convolution work within a batch.
    if history is None:
        frame_ids, gather = ids, None
    else:
        frame_ids, gather = np.unique(history[ids].ravel(), return_inverse=True)
        gather = gather.reshape(len(ids), -1)
    for name, (patches, valid) in branches.items():
        x, mask = patches[frame_ids], valid[frame_ids, :, None]
        z = x @ params[name + "_w"] + params[name + "_b"]
        positive = (z > 0) & mask
        counts = mask.sum(axis=1)
        pooled.append((z * positive).sum(axis=1) / counts)
        cache[name] = (x, positive, counts)
    sensors = np.column_stack(pooled)
    if gather is not None:
        sensors = sensors[gather].reshape(len(ids), -1)
    features = np.column_stack([sensors, time[ids]])
    hidden = np.maximum(0, features @ params["hidden_w"] + params["hidden_b"])
    scores = hidden @ params["output_w"] + params["output_b"]
    return scores[:, 0], (cache, features, hidden, gather)


def gradients(params, state, error):
    """Backpropagate standardized mean squared error to both temporal branches."""
    cache, features, hidden, gather = state
    delta = 2 * error[:, None] / len(error)
    grad = {"output_w": hidden.T @ delta, "output_b": delta.sum(axis=0)}
    back = (delta @ params["output_w"].T) * (hidden > 0)
    grad["hidden_w"] = features.T @ back
    grad["hidden_b"] = back.sum(axis=0)
    pooled_grad = back @ params["hidden_w"].T
    if gather is not None:
        # Sum every contribution, including repeated startup passes.
        sensor_grad = pooled_grad[:, :-1].reshape(*gather.shape, -1)
        pooled_grad = np.zeros((int(gather.max()) + 1, sensor_grad.shape[-1]))
        np.add.at(pooled_grad, gather, sensor_grad)
    start = 0
    for name, (x, positive, counts) in cache.items():
        end = start + positive.shape[2]
        dz = (pooled_grad[:, start:end] / counts)[:, None, :] * positive
        grad[name + "_w"] = x.reshape(-1, x.shape[-1]).T @ dz.reshape(-1, dz.shape[-1])
        grad[name + "_b"] = dz.sum(axis=(0, 1))
        start = end
    return [grad[k] for k in params]


UNDER_ESTIMATE = {"min_um": 110.0, "max_um": 130.0, "weight": 1.5}


def regression_error(scores, target, actual_um, *, weighted=False):
    """Residual for the squared-error gradient. Apply the weight just once."""
    error = scores - target
    if weighted:
        near = (actual_um >= UNDER_ESTIMATE["min_um"]) & (actual_um <= UNDER_ESTIMATE["max_um"])
        error[near & (error < 0)] *= UNDER_ESTIMATE["weight"]
    return error


def fit(branches, time, train, train_wear, seed, history=None, *, weighted=False):
    rng = np.random.default_rng(seed)
    params = initialize(branches, rng, 1 if history is None else history.shape[1])
    weights = list(params.values())
    optimizer = Adam(weights, rate=SETTINGS["learning_rate"])
    center, scale = train_wear.mean(), train_wear.std()
    if scale <= 0:
        raise ValueError("Training wear is constant")
    target = (train_wear - center) / scale
    batch = SETTINGS["batch_size"]
    for epoch in range(1, SETTINGS["epochs"] + 1):
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            scores, state = forward(params, branches, time, train[ids], history)
            error = regression_error(scores, target[ids], train_wear[ids], weighted=weighted)
            optimizer.update(weights, gradients(params, state, error))
        if epoch % 25 == 0:
            print(f"  Epoch {epoch}/{SETTINGS['epochs']}", flush=True)
    return params, center, scale


def baseline(folder, rows):
    """Align the saved 17-input held-out estimates; never use them for fitting."""
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if (report["inspection_um"] != INSPECTION_UM or report["hold_seconds"] != HOLD_SECONDS
            or "with_time_17" not in report["summary"]
            or report["seeds"] != list(SEEDS)
            or report["settings"] != {k: v for k, v in ANN_SETTINGS.items() if k != "seed"}):
        raise ValueError("Incompatible ANN reference settings")
    saved = read_rows(folder / "alerts.csv")
    index = {key(r): r for r in saved}
    if len(index) != len(saved) or len(rows) != len(saved) or set(index) != set(map(key, rows)):
        raise ValueError("ANN and CNN pass IDs disagree")
    for row in rows:
        ref = index[key(row)]
        if (float(ref["wear_um"]) != float(row["wear"]) or float(ref["contact_s"]) != float(row[TIME])
                or not np.isfinite(float(ref["with_time_17_um"]))):
            raise ValueError(f"ANN label, contact time or estimate invalid at {key(row)}")
    return index


def evaluate(rows, reference, predictions, folder, recipe):
    passes = []
    for i, row in enumerate(rows):
        machine, tool, run = key(row)
        r = dict(machine=machine, tool=tool, run=run, contact_s=float(row[TIME]),
                 wear_um=float(row["wear"]), ann17_um=float(reference[key(row)]["with_time_17_um"]),
                 cnn_um=float(predictions[i].mean()))
        for seed, estimate in zip(SEEDS, predictions[i], strict=True):
            r[f"cnn_seed_{seed}_um"] = float(estimate)
        passes.append(r)
    passes.sort(key=key)
    records, totals = [], {}
    for _, group in groupby(passes, key=lambda row: key(row)[:2]):
        segment = list(group)
        for model in ("ann17", "cnn"):
            records.append(tool_metrics(segment, model))
    if any(r["ann17_held"] != int(reference[key(r)]["with_time_17_held"]) for r in passes):
        raise ValueError("Replayed ANN decisions disagree with the saved baseline.")
    print("Model    Tool MAE (um)  Accuracy  Precision  Recall  Specificity  High F1   FP   FN")
    for model in ("ann17", "cnn"):
        metrics = measure(passes, model)
        metrics["equal_tool_mae_um"] = float(np.mean([r["mae_um"] for r in records if r["model"] == model]))
        totals[model] = metrics
        fields = ("accuracy_pct", "precision_pct", "recall_pct", "specificity_pct", "high_wear_f1_pct")
        percentages = [f"{metrics[k]:8.2f}%" if metrics[k] is not None else "      N/A" for k in fields]
        print(f"{model:7} {metrics['equal_tool_mae_um']:13.2f} " + " ".join(percentages)
              + f" {metrics['fp']:4} {metrics['fn']:4}")
    print("Tool   First warning delay (passes, positive = late)   Misses   False alarms   ANN -> CNN")
    for left, right in zip(records[::2], records[1::2], strict=True):
        print(f"{left['tool']:4} {str(left['delay_passes']):>10} -> {str(right['delay_passes']):<9} "
              f"{left['fn']:>22} -> {right['fn']:<4} {left['fp']:>8} -> {right['fp']}")
    for filename, values in (("summary.csv", list(totals.values())), ("per_tool.csv", records),
                             ("predictions.csv", passes)):
        with (folder / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    report = dict(recipe, summary=totals, per_tool=records, scored_passes=len(rows),
                  evaluation="Leave one tool out, mean of three seeds before thresholding. Development results.")
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def train(folder, ann, *, without_time=False, history_length=1, weighted=False):
    rows, tools, _, time, wear = load_passes()
    reference = baseline(ann, rows)
    sequences = load_sequences(rows)
    recipe = dict(settings=SETTINGS, signals=schema(), seeds=SEEDS, inspection_um=INSPECTION_UM,
                  hold_seconds=HOLD_SECONDS, time_input=None if without_time else TIME, ann_source=ann.name,
                  cache_hash=digest(CACHE), data_hash=digest(DATA / "passes.csv"),
                  baseline_hash=digest(ann / "alerts.csv"), script_hash=digest(Path(__file__)))
    history = None
    if history_length != 1:
        history = pass_history(rows, history_length)
        recipe.update(history_length=history_length, startup="repeat first pass; reset on tool change or gap")
    if weighted:
        recipe["underestimate_penalty"] = UNDER_ESTIMATE
        print("Extra weight for underestimates (inclusive):", UNDER_ESTIMATE, flush=True)
    recipe_file = folder / "recipe.json"
    if folder.exists():
        if json.loads(recipe_file.read_text(encoding="utf-8")) != json.loads(json.dumps(recipe)):
            raise ValueError("Settings, data or code changed. Start a new run without --resume.")
    else:
        folder.mkdir(parents=True)
        recipe_file.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    print("Run:", folder, flush=True)
    print("Training settings:", SETTINGS, "Seeds:", SEEDS, flush=True)
    predictions = np.full((len(rows), len(SEEDS)), np.nan)
    for tool in np.unique(tools):
        train_ids, held = np.flatnonzero(tools != tool), np.flatnonzero(tools == tool)
        branches, contact, scaling = prepare_fold(sequences, None if without_time else time, train_ids)
        for i, seed in enumerate(SEEDS):
            file = folder / f"held_tool_{tool}_seed_{seed}.npz"
            if file.exists():
                with np.load(file, allow_pickle=False) as checkpoint:
                    if int(checkpoint["held_tool"]) != tool or int(checkpoint["seed"]) != seed:
                        raise ValueError(f"Wrong tool or seed in {file}")
                    params = {k: checkpoint[k] for k in checkpoint.files if k.endswith(("_w", "_b"))}
                    center, scale = checkpoint["wear_center"], checkpoint["wear_scale"]
                    for k, v in scaling.items():
                        np.testing.assert_allclose(checkpoint[k], v, atol=1e-10, rtol=1e-8)
                print(f"Restored held tool {tool}, seed {seed}", flush=True)
            else:
                print(f"Holding out tool {tool}, seed {seed}", flush=True)
                params, center, scale = fit(branches, contact, train_ids, wear[train_ids], seed,
                                            history, weighted=weighted)
                temporary = file.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **params, **scaling, wear_center=center, wear_scale=scale,
                                    seed=seed, held_tool=tool, train_tools=np.unique(tools[train_ids]))
                temporary.replace(file)
            for start in range(0, len(held), SETTINGS["batch_size"]):
                ids = held[start:start + SETTINGS["batch_size"]]
                values, _ = forward(params, branches, contact, ids, history)
                predictions[ids, i] = values * scale + center
        del branches
    if not np.isfinite(predictions).all():
        raise ValueError("Invalid held-out estimates.")
    evaluate(rows, reference, predictions, folder, recipe)
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train all nine held-out folds and compare against ANN17")
    parser.add_argument("--ann", type=Path, help="ANN accuracy folder with metrics.json and alerts.csv")
    parser.add_argument("--resume", type=Path, help="Continue an interrupted CNN run in its printed output folder")
    args = parser.parse_args()
    if args.train:
        if args.resume is not None:
            recipe_file = args.resume / "recipe.json"
            if not recipe_file.is_file():
                parser.error("--resume needs an existing CNN run folder containing recipe.json")
            if args.ann is None:
                args.ann = ANN_RESULTS / json.loads(recipe_file.read_text(encoding="utf-8"))["ann_source"]
        if args.ann is None:
            candidates = sorted(p.parent for p in ANN_RESULTS.glob("*/metrics.json") if (p.parent / "alerts.csv").is_file())
            if not candidates:
                parser.error("Supply --ann or run compare_milling_accuracy.py --run first.")
            args.ann = candidates[-1]
        train(args.resume or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"), args.ann)
    else:
        parser.print_help()
