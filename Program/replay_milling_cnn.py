"""Replay completed passes for Tools 1 and 9 using their held-out CNNs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_milling_hold import key, replay
from save_milling_cnn import DESTINATION, OUTPUT, load_passes, load_sequences, predict_file


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ToolMonitor:
    """One monitor per machine. Use a new installation ID for each replacement."""

    def __init__(self, model_path):
        self.model_path = model_path
        with np.load(model_path, allow_pickle=False) as model:
            self.trigger = float(model["advisory_um"])
            self.reference = float(model["inspection_um"])
            self.hold = float(model["hold_seconds"])
        self.reset()

    def reset(self):
        self.tool = None
        self.previous = None
        self.last_high = None
        self.active = False

    def update(self, tool, contact_s, estimate):
        if not np.isfinite([contact_s, estimate]).all() or contact_s < 0:
            raise ValueError("Invalid time or estimate")
        if tool != self.tool:
            self.reset()
            self.tool = tool
        if self.previous is not None and contact_s <= self.previous:
            raise ValueError("Cutting time must increase within a tool")
        self.previous = contact_s
        if estimate >= self.trigger:
            self.last_high = contact_s
        active = self.last_high is not None and contact_s - self.last_high < self.hold
        started = active and not self.active
        self.active = active
        return active, started

    def predict_pass(self, tool, contact_s, frames):
        signals = {name: [values] for name, values in frames.items()}
        wear = float(predict_file(self.model_path, signals, [contact_s])[0])
        active, started = self.update(tool, contact_s, wear)
        return wear, active, started


def check_clock(model_path):
    monitor = ToolMonitor(model_path)
    high = monitor.trigger
    low = high - 1
    assert monitor.update(1, 0, high) == (True, True)
    assert monitor.update(1, 20, high) == (True, False)
    assert monitor.update(1, 20 + monitor.hold - 0.01, low) == (True, False)
    assert monitor.update(1, 20 + monitor.hold, low) == (False, False)
    assert monitor.update(1, 21 + monitor.hold, high) == (True, True)
    assert monitor.update(9, 22 + monitor.hold, low) == (False, False)


def main(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    saved = read_csv(OUTPUT / manifest["source"] / "predictions.csv")
    predictions = {key(r): r for r in saved}
    rows, tools, _, times, wear = load_passes()
    if len(predictions) != len(saved) or set(predictions) != set(map(key, rows)):
        raise ValueError("Saved and prepared passes differ")
    series = load_sequences(rows)
    events = read_csv(folder / "alerts.csv")
    check_clock(folder / "held_tool_1.npz")
    for tool in (1, 9):
        model_path = folder / f"held_tool_{tool}.npz"
        with np.load(model_path, allow_pickle=False) as model:
            if int(model["held_tool"]) != tool or tool in model["train_tools"]:
                raise ValueError("Expected the matching held-out model")
        monitor = ToolMonitor(model_path)
        ids = np.flatnonzero(tools == tool)
        reference = [dict(predictions[key(rows[i])], contact_s=float(times[i])) for i in ids]
        replay(reference, "cnn", monitor.reference, trigger=monitor.trigger)
        starts, misses, errors = [], [], []
        for i, row in zip(ids, reference, strict=True):
            if times[i] != float(predictions[key(rows[i])]["contact_s"]) or wear[i] != float(row["wear_um"]):
                raise ValueError(f"Pass data changed at {key(row)}")
            frames = {name: values[i] for name, values in series.items()}
            score, active, started = monitor.predict_pass(tool, times[i], frames)
            errors.append(abs(score - float(row["cnn_um"])))
            if active != bool(int(row["cnn_held"])):
                raise ValueError(f"Alert mismatch at {key(row)}")
            if started:
                starts.append(int(row["run"]))
            if wear[i] >= monitor.reference and not active:
                misses.append(int(row["run"]))
        expected = [int(r["run"]) for r in events if int(r["tool"]) == tool
                    and float(r["trigger_um"]) == monitor.trigger]
        if starts != expected or max(errors) > 1e-6:
            raise ValueError(f"Tool {tool} export mismatch")
        print(f"Tool {tool}: {len(ids)} passes, max error vs saved {max(errors):.6g} um, "
              f"alert starts {starts}, missed high passes {len(misses)}")
        if starts:
            print("Misses after first alert:", [n for n in misses if n > starts[0]])
    print("PASS: saved alerts, hold refresh, expiry and tool reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="Extracted CNN export folder")
    args = parser.parse_args()
    folder = args.folder
    if folder is None:
        runs = sorted(p.parent for p in DESTINATION.glob("*/all_tools.npz")
                      if (p.parent / "manifest.json").exists())
        if not runs:
            parser.error("Pass --folder with a verified CNN export")
        folder = runs[-1]
    main(folder)
