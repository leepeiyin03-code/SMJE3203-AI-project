"""Build per-pass sensor sequences from the milling ZIP. No model fitting."""
import argparse
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import h5py
import numpy as np

from prepare_milling import CHANNELS, LABELS, OUTPUT, ROOT, read_index, vector
from train_milling_ann import load_passes

FRAME_MS = 20
CACHE = OUTPUT / "cnn" / "sequences.npz"


def sequence(handle, source):
    """Keep consecutive, complete frames on this signal group's own clock."""
    rate, channels = CHANNELS[source]
    width, remainder = divmod(rate * FRAME_MS, 1000)
    if remainder or width < 1:
        raise ValueError(f"Invalid frame duration for {source}")
    group = handle["signals_" + source]
    times = vector(group, "time_" + source)
    if not np.allclose(np.diff(times), 1 / rate, rtol=0.05, atol=0):
        raise ValueError(f"{source} sample intervals disagree with {rate} Hz")
    usable = len(times) // width * width
    if usable < width:
        raise ValueError(f"No complete {source} frame")
    columns = []
    for name in channels:
        signal = vector(group, name)
        if len(signal) != len(times) or np.ptp(signal) == 0:
            raise ValueError(f"Check length and variation for {name}")
        blocks = signal[:usable].reshape(-1, width)
        columns.extend([blocks.mean(axis=1), np.sqrt(np.mean(blocks ** 2, axis=1))])
    return np.column_stack(columns).astype(np.float32)


def schema():
    return dict(frame_ms=FRAME_MS, channels=CHANNELS, stats=["mean", "rms"])


def prepare(path, preview):
    prepared, *_ = load_passes()
    if preview:
        prepared = [row for row in prepared if int(row["run"]) == 1]
    groups = {name: [] for name in CHANNELS}
    with ZipFile(path) as archive:
        index, files = read_index(archive)
        lookup = {r["filename"]: r for r in index}
        for i, row in enumerate(prepared, 1):
            name = row["filename"]
            try:
                source = lookup[name]
                with h5py.File(io.BytesIO(archive.read(files[name])), "r") as handle:
                    for field in LABELS:
                        if int(row[field]) != source[field] or handle["labels"][field][()].item() != source[field]:
                            raise ValueError(f"Label mismatch for {field}")
                    for group in CHANNELS:
                        groups[group].append(sequence(handle, group))
            except (KeyError, ValueError, OSError, TypeError) as exc:
                raise ValueError(f"Invalid pass {name}: {exc}") from exc
            if i % 500 == 0:
                print(f"Prepared {i}/{len(prepared)}", flush=True)
    cache = {"schema": json.dumps(schema(), sort_keys=True),
             "ids": np.array([[int(r[k]) for k in ("machine", "tool", "run")] for r in prepared])}
    for name, sequences in groups.items():
        lengths = np.array([len(v) for v in sequences])
        print(f"{name}: {lengths.min()} to {lengths.max()} frames per pass, {sequences[0].shape[1]} channels")
        cache[name] = np.concatenate(sequences)
        cache[name + "_lengths"] = lengths
    if preview:
        print(f"Preview: {len(prepared)} passes. No files saved.")
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE.parent, delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, **cache)
    temporary.replace(CACHE)
    print(f"Saved {len(prepared)} passes:", CACHE)


def load_sequences(rows):
    if not CACHE.exists():
        raise FileNotFoundError("Run python prepare_milling_cnn.py --all first.")
    expected = np.array([[int(r[k]) for k in ("machine", "tool", "run")] for r in rows])
    sequences = {}
    with np.load(CACHE, allow_pickle=False) as data:
        if data["schema"].item() != json.dumps(schema(), sort_keys=True) or not np.array_equal(data["ids"], expected):
            raise ValueError("Prepared pass order or signal recipe changed. Run prepare_milling_cnn.py --all.")
        for source, (_, channels) in CHANNELS.items():
            values, lengths = data[source], data[source + "_lengths"]
            if (lengths.shape != (len(rows),) or not np.issubdtype(lengths.dtype, np.integer)
                    or (lengths < 1).any() or values.shape != (lengths.sum(), 2 * len(channels))
                    or not np.isfinite(values).all()):
                raise ValueError(f"Invalid cached {source} sequences")
            sequences[source] = np.split(values, lengths.cumsum()[:-1])
    return sequences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preview", action="store_true", help="Check one pass per tool without writing")
    action.add_argument("--all", action="store_true", help="Build the full sequence cache")
    parser.add_argument("--archive", type=Path, help="Path to the original milling ZIP")
    args = parser.parse_args()
    if args.archive is None:
        matches = list(ROOT.glob("Multivariate time series data of milling processes*.zip"))
        if len(matches) != 1:
            parser.error("Specify the milling ZIP with --archive")
        args.archive = matches[0]
    prepare(args.archive, args.preview)
