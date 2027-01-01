"""Prepare pass-level milling features directly from the original ZIP."""
import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Dataset" / "milling_prepared"
# Each group has its own clock. Never pair the signals by sample index.
CHANNELS = {
    "sensor": (25000, ["force_sensor_x", "force_sensor_y", "force_sensor_z"]),
    "machine": (500, ["torque_spindle"]),
}
STATS = ("mean", "std", "rms", "range")
FEATURES = [f"{name}_{stat}" for _, names in CHANNELS.values()
            for name in names for stat in STATS]
LABELS = ["machine", "tool", "run", "cumulated_tool_contact_time", "wear"]


def read_index(archive):
    members = [item for item in archive.infolist() if not item.is_dir()]
    files = {Path(item.filename).name: item for item in members}
    if len(files) != len(members):
        raise ValueError("Duplicate filenames in ZIP")
    with archive.open(files["filelist.csv"]) as stream:
        rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    names = {row["filename"] for row in rows}
    if len(rows) != len(names) or names != {n for n in files if n.endswith(".h5")}:
        raise ValueError("filelist.csv and HDF5 filenames disagree")
    for row in rows:
        for key in LABELS:
            row[key] = int(row[key])
    rows.sort(key=lambda row: (row["tool"], row["run"]))
    previous = {}
    for row in rows:
        tool = row["tool"]
        last = previous.get(tool)
        if row["run"] != (last["run"] + 1 if last else 1):
            raise ValueError(f"Duplicate or missing run for tool {tool}")
        if last and (row["machine"] != last["machine"]
                     or row["cumulated_tool_contact_time"] <= last["cumulated_tool_contact_time"]):
            raise ValueError(f"Check run order and machine for tool {tool}")
        previous[tool] = row
    return rows, files


def vector(group, name):
    values = group[name][()]
    if values.ndim != 2 or values.shape[0] != 1 or values.size < 2:
        raise ValueError(f"{name}: unexpected shape {values.shape}")
    values = values[0].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: missing or infinite reading")
    return values


def extract_pass(handle, row):
    for key in LABELS:
        label = handle["labels"][key][()].item()
        if label != row[key]:
            raise ValueError(f"{key}: file label {label} differs from CSV {row[key]}")
    features = {}
    for source, (rate, channels) in CHANNELS.items():
        group = handle["signals_" + source]
        time = vector(group, "time_" + source)
        # Allow rounding of float32 timestamps, while flagging missing samples.
        if not np.allclose(np.diff(time), 1 / rate, rtol=0.05, atol=0):
            raise ValueError(f"{source}: irregular sample intervals")
        for name in channels:
            x = vector(group, name)
            if len(x) != len(time) or np.ptp(x) == 0:
                raise ValueError(f"{name}: length mismatch or constant signal")
            values = (x.mean(), x.std(), np.sqrt(np.mean(x ** 2)), np.ptp(x))
            for stat, value in zip(STATS, values):
                features[f"{name}_{stat}"] = float(value)
    return features


def prepare(path, full):
    output = OUTPUT / ("full" if full else "preview")
    with ZipFile(path) as archive:
        rows, files = read_index(archive)
        counts = Counter(row["tool"] for row in rows)
        print(f"Index: {len(rows)} passes, {len(counts)} tools. Passes per tool: {dict(counts)}")
        if not full:
            rows = [r for r in rows if r["run"] in (1, counts[r["tool"]])]
        output.mkdir(parents=True, exist_ok=True)
        accepted = Counter()
        with (output / "passes.csv").open("w", newline="", encoding="utf-8") as data, \
             (output / "audit.csv").open("w", newline="", encoding="utf-8") as audit:
            writer = csv.DictWriter(data, fieldnames=["filename", *LABELS, *FEATURES])
            log = csv.DictWriter(audit, fieldnames=["filename", "tool", "status", "reason", "notes"])
            writer.writeheader()
            log.writeheader()
            for i, row in enumerate(rows, 1):
                name, tool = row["filename"], row["tool"]
                notes = []
                if row["machine"] == 2:
                    notes.append("Possible spindle torque aliasing")
                if tool in (7, 8):
                    notes.append("XY coordinate rotation")
                if tool == 8:
                    notes.append("Fresh-tool runs missing")
                audit_row = dict(filename=name, tool=tool, notes=" | ".join(notes))
                try:
                    with h5py.File(io.BytesIO(archive.read(files[name])), "r") as handle:
                        features = extract_pass(handle, row)
                except (BadZipFile, OSError, KeyError, ValueError, TypeError) as error:
                    log.writerow(dict(**audit_row, status="review", reason=str(error)))
                else:
                    # Keep the source contact-time field unchanged. Only FEATURES are model inputs.
                    writer.writerow({**row, **features})
                    accepted[tool] += 1
                    log.writerow(dict(**audit_row, status="kept", reason=""))
                if i % 500 == 0:
                    print(f"Checked {i}/{len(rows)}", flush=True)
        kept = sum(accepted.values())
        print(f"Kept {kept}/{len(rows)} passes. Review: {len(rows)-kept}. Features: {len(FEATURES)}")
        print("Kept per tool:", dict(accepted))
        print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Path to the original milling ZIP")
    parser.add_argument("--all", action="store_true", help="Process every run instead of a preview")
    args = parser.parse_args()
    if args.archive is None:
        matches = list(ROOT.glob("Multivariate time series data of milling processes*.zip"))
        if len(matches) != 1:
            parser.error("Specify the milling ZIP using --archive")
        args.archive = matches[0]
    prepare(args.archive, args.all)
