"""Copy verified ANN17 weights with an early advisory and verify held-out decisions."""
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compare_milling_hold import key, replay
from milling_ann_monitor import AnnMonitor
from save_milling_ann import OUTPUT, ROOT, EARLY_UM, HOLD_SECONDS, INSPECTION_UM, load_passes, predict_file


def package(source):
    rows, tools, sensors, time, wear = load_passes()
    values = np.column_stack((sensors, time))
    folder = ROOT / "Results" / "milling_ann_advisory" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    alerts = []
    errors = []
    for tool in [0, *np.unique(tools)]:
        filename = f"held_tool_{tool}.npz" if tool else "all_tools.npz"
        with np.load(source / filename, allow_pickle=False) as saved:
            model = dict(saved)
        if (int(model["held_tool"]) != tool or float(model["inspection_um"]) != INSPECTION_UM
                or float(model["hold_seconds"]) != HOLD_SECONDS):
            raise ValueError(f"Unexpected settings in {filename}")
        model["advisory_um"] = EARLY_UM
        np.savez_compressed(folder / filename, **model)
        monitor = AnnMonitor(folder / filename)
        ids = np.flatnonzero(tools == tool) if tool else np.arange(len(rows))
        expected = predict_file(source / filename, values[ids]).reshape(-1)
        decisions = []
        for i, estimate in zip(ids, expected, strict=True):
            machine, tool_id, run = key(rows[i])
            result = monitor.predict_pass((machine, tool_id), rows[i])
            errors.append(abs(result["wear_um"] - estimate))
            if tool:
                decisions.append(dict(machine=machine, tool=tool_id, run=run, contact_s=time[i],
                                      wear_um=wear[i], ann_um=float(estimate), **{
                                          "active": int(result["advisory_active"]),
                                          "started": int(result["new_alert"])}))
        if tool:
            replay(decisions, "ann", INSPECTION_UM, trigger=EARLY_UM)
            if any(r["active"] != r["ann_held"] for r in decisions):
                raise ValueError(f"Advisory mismatch for tool {tool}")
            alerts.extend(decisions)
    if max(errors) > 1e-6:
        raise ValueError("Prediction mismatch")
    misses = sum(r["wear_um"] >= INSPECTION_UM and not r["active"] for r in alerts)
    early = sum(r["wear_um"] < INSPECTION_UM and r["active"] for r in alerts)
    manifest.update(advisory_um=EARLY_UM, history_passes=1, source_export=source.name,
                    hold_seconds=HOLD_SECONDS, inspection_um=INSPECTION_UM,
                    held_out_misses=int(misses), held_out_early_passes=int(early))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "advisory_replay.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(alerts[0]))
        writer.writeheader()
        writer.writerows(alerts)
    shutil.copyfile(Path(__file__).with_name("milling_ann_monitor.py"), folder / "milling_ann_monitor.py")
    with ZipFile(folder / "ANN17_advisory.zip", "x") as archive:
        for file in sorted(folder.iterdir()):
            if file.suffix in (".npz", ".py", ".csv", ".json"):
                archive.write(file, file.name)
    print(f"{len(alerts)} held-out passes, {misses} misses, {early} early passes, max difference {max(errors):.3g} um")
    print("Saved:", folder)


if __name__ == "__main__":
    exports = sorted(f.parent for f in OUTPUT.glob("*/all_tools.npz") if (f.parent / "manifest.json").exists())
    if not exports:
        raise FileNotFoundError("Expected a completed ANN17 export")
    package(exports[-1])
