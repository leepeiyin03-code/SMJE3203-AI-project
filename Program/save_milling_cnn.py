"""Package held-out milling CNNs. Only --train fits a new all-tool ensemble."""
import argparse
import csv
import json
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compare_milling_hold import key, replay
from train_milling_cnn import (
    CACHE, DATA, HOLD_SECONDS, INSPECTION_UM, OUTPUT, ROOT, SEEDS, SETTINGS, TIME,
    digest, fit, forward, load_passes, load_sequences, prepare_fold, schema,
)

ADVISORY_UM = 115.0
DESTINATION = ROOT / "Results" / "milling_cnn_export"


def predict_file(path, sequences, contact_s, *, history=None):
    """Pass one tool's ordered frame arrays and accumulated cutting seconds."""
    times = np.asarray(contact_s, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Expected nonnegative cutting times, one per pass")
    with np.load(path, allow_pickle=False) as model:
        if json.loads(str(model["signals"])) != json.loads(json.dumps(schema())):
            raise ValueError("Unexpected signal order or frame settings")
        length = int(model["history_length"]) if "history_length" in model else 1
        ids = np.arange(len(times))
        if length > 1:
            if (history is None or history.shape != (len(times), length)
                    or not np.issubdtype(history.dtype, np.integer)
                    or (history < 0).any() or (history > ids[:, None]).any()
                    or not np.array_equal(history[:, -1], ids)):
                raise ValueError("Provide ordered same-tool pass_history for this model")
        elif history is not None:
            raise ValueError("Single-pass models take no history")
        branches = {}
        width = int(model["kernel_frames"])
        for name in schema()["channels"]:
            series = sequences[name]
            if len(series) != len(times):
                raise ValueError("Need both signal groups for each pass")
            mean, scale = model[name + "_mean"], model[name + "_scale"]
            lengths = np.array([len(seq) - width + 1 for seq in series])
            if (lengths < 1).any():
                raise ValueError("Too few frames")
            patches = np.zeros((len(times), lengths.max(), width * len(mean)), dtype=np.float32)
            for i, seq in enumerate(series):
                if seq.shape != (len(seq), len(mean)) or not np.isfinite(seq).all():
                    raise ValueError(f"Invalid {name} frames")
                x = (seq - mean) / scale
                windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=0)
                patches[i, :lengths[i]] = windows.transpose(0, 2, 1).reshape(len(windows), -1)
            branches[name] = patches, np.arange(lengths.max())[None, :] < lengths[:, None]
        clock = (times[:, None] - model["time_mean"]) / model["time_scale"]
        estimates = []
        for seed in model["seeds"]:
            prefix = f"seed_{seed}_"
            params = {k[len(prefix):]: model[k] for k in model.files if k.startswith(prefix)}
            scores, _ = forward(params, branches, clock, ids, history)
            estimates.append(scores * model["wear_scale"] + model["wear_center"])
        values = np.stack(estimates, axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Invalid wear prediction")
        return values.mean(axis=1)


def verify(path, sequences, times, ids, expected):
    errors = []
    for start in range(0, len(ids), SETTINGS["batch_size"]):
        batch = ids[start:start + SETTINGS["batch_size"]]
        signals = {name: [series[i] for i in batch] for name, series in sequences.items()}
        values = predict_file(path, signals, times[batch])
        np.testing.assert_allclose(values, expected[batch], rtol=0, atol=1e-6)
        errors.append(float(np.max(np.abs(values - expected[batch]))))
    return max(errors)


def export(path, source, tool, tools, sequences, times, wear, expected):
    model = dict(seeds=SEEDS, held_tool=tool, signals=json.dumps(schema()),
                 kernel_frames=SETTINGS["kernel_frames"], advisory_um=ADVISORY_UM,
                 inspection_um=INSPECTION_UM, hold_seconds=HOLD_SECONDS)
    ids = np.flatnonzero(tools != tool)
    model["train_tools"] = np.unique(tools[ids])
    if tool == 0:
        branches, clock, scalers = prepare_fold(sequences, times, ids)
        model.update(scalers)
    for seed in SEEDS:
        if tool == 0:
            params, center, scale = fit(branches, clock, ids, wear[ids], seed)
            model.update(wear_center=center, wear_scale=scale)
        else:
            with np.load(source / f"held_tool_{tool}_seed_{seed}.npz", allow_pickle=False) as saved:
                if int(saved["held_tool"]) != tool or int(saved["seed"]) != seed:
                    raise ValueError("Incorrect checkpoint identity")
                np.testing.assert_array_equal(saved["train_tools"], model["train_tools"])
                params = {}
                for k, value in saved.items():
                    if k.endswith(("_w", "_b")):
                        params[k] = value
                    elif k not in ("held_tool", "train_tools", "seed"):
                        if k in model:
                            np.testing.assert_array_equal(model[k], value)
                        model[k] = value
        model.update({f"seed_{seed}_{k}": v for k, v in params.items()})
    np.savez_compressed(path, **model)
    if tool:
        return verify(path, sequences, times, np.flatnonzero(tools == tool), expected)
    sample = ids[:10]
    scores = []
    for seed in SEEDS:
        prefix = f"seed_{seed}_"
        params = {k[len(prefix):]: v for k, v in model.items() if k.startswith(prefix)}
        scores.append(forward(params, branches, clock, sample)[0])
    check = np.mean(scores, axis=0) * model["wear_scale"] + model["wear_center"]
    verify(path, sequences, times, sample, check)


def alert_report(rows, folder):
    events, summary = [], []
    for trigger in (INSPECTION_UM, ADVISORY_UM):
        for (machine, tool), group in groupby(rows, lambda r: key(r)[:2]):
            run = [dict(r, contact_s=float(r["contact_s"])) for r in group]
            previous = [int(r["cnn_held"]) for r in run]
            counts = replay(run, "cnn", INSPECTION_UM, trigger=trigger)
            if trigger == INSPECTION_UM and previous != [r["cnn_held"] for r in run]:
                raise ValueError("Saved warning decisions differ from replay")
            starts = [i for i, r in enumerate(run) if r["cnn_held"] and
                      (i == 0 or not run[i - 1]["cnn_held"])]
            high = next(i for i, r in enumerate(run) if float(r["wear_um"]) >= INSPECTION_UM)
            early = 0
            for i in starts:
                row = run[i]
                below = float(row["wear_um"]) < INSPECTION_UM
                early += int(below)
                events.append(dict(trigger_um=trigger, machine=machine, tool=tool, run=row["run"],
                                   contact_s=row["contact_s"], wear_um=row["wear_um"],
                                   cnn_um=row["cnn_um"], below_reference=below))
            summary.append(dict(trigger_um=trigger, machine=machine, tool=tool, alert_starts=len(starts),
                                early_starts=early, delay_passes=starts[0]-high if starts else None,
                                misses=counts["misses"], false_alarm_passes=counts["false_alarms"]))
        subset = [r for r in summary if r["trigger_um"] == trigger]
        print(trigger, "um:", sum(r["alert_starts"] for r in subset), "alerts,",
              sum(r["early_starts"] for r in subset), "started below 120 um")
    for name, data in (("alerts.csv", events), ("per_tool.csv", summary)):
        with (folder / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)


def save(source, train):
    recipe = json.loads((source / "recipe.json").read_text(encoding="utf-8"))
    if (recipe.get("history_length", 1) != 1 or recipe["settings"] != SETTINGS or recipe["seeds"] != list(SEEDS)
            or recipe["signals"] != json.loads(json.dumps(schema())) or recipe["time_input"] != TIME
            or recipe["cache_hash"] != digest(CACHE) or recipe["data_hash"] != digest(DATA / "passes.csv")
            or recipe["inspection_um"] != INSPECTION_UM or recipe["hold_seconds"] != HOLD_SECONDS):
        raise ValueError("Source run differs from the current milling recipe or dataset")
    rows, tools, _, times, wear = load_passes()
    sequences = load_sequences(rows)
    with (source / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = sorted(csv.DictReader(stream), key=key)
    if list(map(key, saved)) != list(map(key, rows)):
        raise ValueError("Prediction IDs do not match the prepared passes")
    np.testing.assert_array_equal([float(r["wear_um"]) for r in saved], wear)
    np.testing.assert_array_equal([float(r["contact_s"]) for r in saved], times)
    expected = np.array([float(r["cnn_um"]) for r in saved])
    folder = DESTINATION / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    errors = {}
    for tool in np.unique(tools):
        path = folder / f"held_tool_{tool}.npz"
        errors[int(tool)] = export(path, source, int(tool), tools, sequences, times, wear, expected)
        print(f"Tool {tool}: maximum difference {errors[int(tool)]:.6g} um", flush=True)
    alert_report(saved, folder)
    if train:
        export(folder / "all_tools.npz", source, 0, tools, sequences, times, wear, expected)
    manifest = dict(source=source.name, recipe=recipe, advisory_um=ADVISORY_UM,
                    passes=len(rows), max_difference_um_by_tool=errors, all_tools_fit=train,
                    scope="Held-out predictions for evaluation. Any all_tools fit is for demo only.",
                    event_rule="First active pass after an inactive pass or start of tool. Reset for each tool.")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ZipFile(folder / "CNN_verified.zip", "x") as archive:
        for path in sorted(folder.iterdir()):
            if path.suffix in (".json", ".npz", ".csv"):
                archive.write(path, path.name)
    print("Saved:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Completed milling CNN run folder")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true", help="Export saved folds without fitting")
    action.add_argument("--train", action="store_true", help="Also train the all-tool demo ensemble")
    args = parser.parse_args()
    source = args.source
    if source is None:
        runs = sorted(p.parent for p in OUTPUT.glob("*/predictions.csv") if (p.parent / "recipe.json").exists())
        if not runs:
            parser.error("No completed milling CNN run found")
        source = runs[-1]
    save(source, args.train)
