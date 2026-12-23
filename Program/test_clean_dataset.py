"""Check generated data against source readings and test alternate inclusion."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from prepare_clean_dataset import (ROOT, COMPACT_SIGNALS, FEATURES, MIN_SPINDLE_VELOCITY,
                                   build, window_features)


def load(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Build into a temporary folder, so the tests never depend on old generated files.
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name)
        cls.manifest = build(ROOT / "Dataset", cls.output)
        cls.size = cls.manifest["window_samples"]
        cls.windows = load(cls.output / "window_features.csv")
        cls.clean = load(cls.output / "cleaned_readings.csv")

    def test_known_statistics(self):
        # A hand-computable vector checks population std and RMS conventions.
        from prepare_clean_dataset import SIGNALS, ERRORS
        result = window_features([{name: value for name in SIGNALS + ERRORS}
                                  for value in (1, 2, 3, 4)])
        self.assertEqual(result["S1_CurrentFeedback__mean"], 2.5)
        self.assertAlmostEqual(result["S1_CurrentFeedback__std"], math.sqrt(1.25))
        self.assertAlmostEqual(result["S1_CurrentFeedback__rms"], math.sqrt(7.5))
        self.assertEqual(result["S1_CurrentFeedback__ptp"], 3)

    def test_provenance_continuity_labels_and_calculation(self):
        readings = {(int(r["experiment_id"]), int(r["sample_index"])): r for r in self.clean}
        labels = {int(r["No"]): r for r in load(ROOT / "Dataset" / "train.csv")}
        sources = {i: load(ROOT / "Dataset" / f"experiment_{i:02d}.csv") for i in labels}
        seen = set()
        for window in self.windows:
            experiment = int(window["experiment_id"])
            start, end = int(window["start_sample"]), int(window["end_sample"])
            self.assertEqual(end - start + 1, self.size)
            self.assertEqual(window["tool_condition"], labels[experiment]["tool_condition"])
            self.assertEqual(int(window["tool_worn"]), int(labels[experiment]["tool_condition"] == "worn"))
            for index in range(start, end + 1):
                key = (experiment, index)
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(readings[key]["machining_process"], window["machining_process"])
                raw = sources[experiment][index]
                self.assertNotEqual(float(raw["M1_CURRENT_FEEDRATE"]), 50)
                self.assertNotEqual(float(raw["X1_ActualPosition"]), 198)
                self.assertGreaterEqual(float(raw["S1_ActualVelocity"]), MIN_SPINDLE_VELOCITY)
            # Recalculate one measured and one derived mean from original data.
            raw_window = sources[experiment][start:end + 1]
            measured = sum(float(r["S1_CurrentFeedback"]) for r in raw_window) / self.size
            derived = sum(float(r["X1_CommandPosition"]) - float(r["X1_ActualPosition"])
                          for r in raw_window) / self.size
            self.assertAlmostEqual(float(window["S1_CurrentFeedback__mean"]), measured)
            self.assertAlmostEqual(float(window["X1_PositionError__mean"]), derived)
            self.assertTrue(all(math.isfinite(float(window[name])) for name in FEATURES))

    def test_splits_and_manifest(self):
        groups = {}
        combined = []
        for split in ("train", "validation", "test"):
            rows = load(self.output / f"{split}_features.csv")
            self.assertTrue(rows)
            self.assertEqual({r["split"] for r in rows}, {split})
            self.assertEqual({r["tool_worn"] for r in rows}, {"0", "1"})
            groups[split] = {r["experiment_id"] for r in rows}
            combined.extend(r["window_id"] for r in rows)
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertCountEqual(combined, [r["window_id"] for r in self.windows])
        manifest = json.loads((self.output / "feature_manifest.json").read_text())
        training = [r for r in self.windows if r["split"] == "train"]
        constants = [name for name in FEATURES if len({r[name] for r in training}) == 1]
        self.assertEqual(constants, manifest["constant_features_in_training_only"])
        compact = manifest["compact_sensor_features"]
        self.assertTrue(set(compact) <= set(manifest["recommended_sensor_features"]))
        self.assertEqual({name.split("__")[0] for name in compact}, set(COMPACT_SIGNALS))

    def test_reproducibility_and_incomplete_option(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            build(ROOT / "Dataset", output)
            for name in ("window_features.csv", "cleaned_readings.csv", "feature_manifest.json"):
                self.assertEqual((output / name).read_bytes(), (self.output / name).read_bytes())
            manifest = build(ROOT / "Dataset", output, include_incomplete=True)
            self.assertTrue(manifest["include_incomplete"])
            ids = {int(r["experiment_id"]) for r in load(output / "cleaned_readings.csv")}
            self.assertEqual(ids, set(range(1, 19)))


if __name__ == "__main__":
    unittest.main()
