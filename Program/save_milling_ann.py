"""Rebuild and export the selected 17-input milling ANN. Fitting requires --train."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from compare_milling_hold import HOLD_SECONDS
from compare_milling_triggers import EARLY_UM
from ensemble_milling_ann import INSPECTION_UM, SEEDS, aligned_scores, find_runs, pass_key
from train_milling_ann import DATA, FEATURES, ROOT, SETTINGS, StandardScaler, TIME, fit_ann, load_passes

OUTPUT = ROOT / "Results" / "milling_ann17"
INPUTS = [*FEATURES, TIME]


def predict_file(path, values):
    """Load an exported three-seed ensemble and return mean flank wear in micrometres."""
    with np.load(path, allow_pickle=False) as model:
        if model["inputs"].tolist() != INPUTS or values.ndim != 2 or values.shape[1] != len(INPUTS):
            raise ValueError("Expected the ordered 16 sensor features followed by contact time.")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite input")
        x = (values - model["mean"]) / model["scale"]
        predictions = []
        for seed in model["seeds"]:
            prefix = f"seed_{seed}_"
            hidden = np.maximum(0, x @ model[prefix + "w1"] + model[prefix + "b1"])
            estimate = hidden @ model[prefix + "w2"] + model[prefix + "b2"]
            predictions.append(estimate * model["wear_scale"] + model["wear_mean"])
        result = np.mean(predictions, axis=0)
        if not np.isfinite(result).all():
            raise ValueError("Invalid model output")
        return result


def export(path, inputs, wear, check_inputs, held_tool, expected=None):
    scaler = StandardScaler().fit(inputs)
    x = scaler.transform(inputs)
    model = dict(inputs=INPUTS, seeds=SEEDS, mean=scaler.mean_, scale=scaler.scale_,
                 wear_mean=wear.mean(), wear_scale=wear.std(), held_tool=held_tool,
                 advisory_um=EARLY_UM, inspection_um=INSPECTION_UM, hold_seconds=HOLD_SECONDS)
    estimates = []
    previous = SETTINGS["seed"]
    try:
        for seed in SEEDS:
            SETTINGS["seed"] = seed
            w1, b1, w2, b2, center, scale = fit_ann(x, wear)
            for name, value in zip(("w1", "b1", "w2", "b2"), (w1, b1, w2, b2), strict=True):
                model[f"seed_{seed}_{name}"] = value
            hidden = np.maximum(0, scaler.transform(check_inputs) @ w1 + b1)
            estimates.append((hidden @ w2 + b2) * scale + center)
    finally:
        SETTINGS["seed"] = previous
    np.savez_compressed(path, **model)
    np.testing.assert_allclose(predict_file(path, check_inputs), np.mean(estimates, axis=0),
                               rtol=0, atol=1e-9)
    if expected is not None:
        return float(np.abs(np.array(estimates) - expected).max())


def save():
    folders, settings = find_runs()
    if settings != {k: v for k, v in SETTINGS.items() if k != "seed"}:
        raise ValueError("Training settings differ from the saved reference.")
    rows, tools, sensors, time, wear = load_passes()
    x = np.column_stack((sensors, time))
    keys = [pass_key(row) for row in rows]
    saved = np.stack([aligned_scores(folders[s], keys, wear) for s in SEEDS])
    folder = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    errors = {}
    for tool in np.unique(tools):
        held = tools == tool
        errors[int(tool)] = export(folder / f"held_tool_{tool}.npz", x[~held], wear[~held],
                                   x[held], int(tool), saved[:, held])
        print(f"Tool {tool}: max difference from saved predictions {errors[int(tool)]:.6g} um", flush=True)
    # Separate full-data fit for future inference. Its training rows cannot validate it.
    export(folder / "all_tools.npz", x, wear, x[:10], 0)
    same = max(errors.values()) < 1e-6
    manifest = dict(inputs=INPUTS, settings=settings, seeds=SEEDS, advisory_um=EARLY_UM, inspection_um=INSPECTION_UM,
                    hold_seconds=HOLD_SECONDS, trained_passes=len(rows), architecture="17-ReLU(8)-linear(1)",
                    sources={s: f.name for s, f in folders.items()}, numpy_version=np.__version__,
                    passes_sha256=hashlib.sha256((DATA / "passes.csv").read_bytes()).hexdigest(),
                    max_difference_um_by_fold=errors, reproduced_within_1e_6_um=same,
                    scope="held_tool_N excludes N. all_tools is a new demo fit with no independent score.")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print("Reproduced saved fold estimates within 0.000001 um:", same)
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Rebuild nine folds and fit a separate all-tool ensemble")
    if parser.parse_args().train:
        save()
    else:
        parser.print_help()
