"""Check that the ANN validation keeps experiments apart and matches its saved report."""

import json
import unittest

import numpy as np

from train_ann import ROOT, load_data
from validate_ann import PAIRS, TEST, held_out, pressure_check, summary, threshold_summary


class ANNValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, rows = load_data(ROOT / "Dataset" / "cleaned")
        cls.info = {int(r["experiment_id"]): (r["tool_condition"], r["feedrate"], r["clamp_pressure"], r["split"])
                    for subset in rows.values() for r in subset}
        cls.report = json.loads((ROOT / "Results" / "ann-validation.json").read_text(encoding="utf-8"))

    def test_pairs_match_in_cutting_conditions_and_avoid_the_test_set(self):
        used = [e for pair in PAIRS for e in pair]
        self.assertEqual(len(used), len(set(used)))
        self.assertFalse(set(used) & set(TEST))
        self.assertEqual({e for e, i in self.info.items() if i[3] == "test"}, set(TEST))
        for unworn, worn in PAIRS:
            self.assertEqual((self.info[unworn][0], self.info[worn][0]), ("unworn", "worn"))
            self.assertEqual(self.info[unworn][1:3], self.info[worn][1:3])

    def test_scored_experiments_are_never_trained_on(self):
        experiments = np.repeat([1, 6, 2, 8], 3)
        y = np.repeat([0, 1, 0, 1], 3)
        x = experiments[:, None].astype(float)
        seen = []

        def fit(x_train, y_train, x_held):
            seen.append((set(x_train.ravel()), set(x_held.ravel())))
            return np.full(len(x_held), .7)

        result = summary(experiments, y, held_out(experiments, [(1, 6), (2, 8)], x, y, fit))
        self.assertEqual(seen, [({2, 8}, {1, 6}), ({1, 6}, {2, 8})])
        self.assertEqual(result["experiments_correct"], 2)

    def test_pressure_check_uses_equal_training_sizes(self):
        check = self.report["clamp_pressure_check"]
        for unseen, seen in zip(check["unseen"]["pairs"], check["seen"]["pairs"]):
            self.assertEqual((unseen["pair"], unseen["training_experiments"]), (seen["pair"], seen["training_experiments"]))

    def test_report_covers_ten_development_experiments(self):
        for result in (self.report["ann_pairs"], self.report["logistic_pairs"], *self.report["ann_longer_training"].values()):
            self.assertEqual({e["experiment_id"] for e in result["experiments"]}, {e for pair in PAIRS for e in pair})
            self.assertEqual(result["experiments_correct"], sum(e["correct"] for e in result["experiments"]))

    def test_threshold_summary_exposes_false_alarm_and_miss_tradeoff(self):
        experiments = np.repeat([1, 6], 2)
        labels = np.array([0, 0, 1, 1])
        scores = np.array([.4, .8, .6, .9])
        lower = threshold_summary(experiments, labels, scores, .5)
        higher = threshold_summary(experiments, labels, scores, .75)
        self.assertEqual(lower["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(higher["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertLess(higher["false_worn_alarms"], lower["false_worn_alarms"])
        self.assertGreater(higher["missed_worn_windows"], lower["missed_worn_windows"])


if __name__ == "__main__":
    unittest.main()
