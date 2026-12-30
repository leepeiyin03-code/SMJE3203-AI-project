"""Check that the improvement test keeps left-out recordings apart and matches its saved report."""
import json
import unittest

import numpy as np

import improve_our_model as trial
import train_our_model as base


class ImprovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = trial.load()
        cls.report = json.loads((base.OUTPUT / "improvements.json").read_text(encoding="utf-8"))

    def test_unfinished_runs_are_never_scored_and_final_test_is_absent(self):
        self.assertFalse({a["run"] for a in self.data["answers"]} & trial.UNFINISHED)
        self.assertFalse(set(self.data["runs"]) & base.FINAL_TEST)

    def test_normal_never_uses_the_run_itself_or_left_out_runs(self):
        for pair in base.PAIRS:
            training = [r for r in sorted(set(self.data["runs"])) if r not in pair]
            for run in [*training, *pair]:
                normal = trial.normal_runs(self.data, run, training)
                self.assertTrue(normal)
                self.assertNotIn(run, normal)
                self.assertFalse(set(normal) & {*pair, 5})
                self.assertFalse(any(self.data["y"][self.data["runs"] == r][0] for r in normal))

    def test_longer_decisions_use_only_earlier_answers_of_the_same_run(self):
        scores = np.arange(len(self.data["answers"]), dtype=float)
        result = trial.longer(self.data, scores, 15)
        for i, answer in enumerate(self.data["answers"]):
            used = [j for j, a in enumerate(self.data["answers"]) if a["run"] == answer["run"] and answer["at"] - 150 < a["at"] <= answer["at"]]
            self.assertAlmostEqual(result[i], np.mean(used))
        np.testing.assert_array_equal(trial.longer(self.data, scores, 5), scores)

    def test_choice_and_cnn_match_the_saved_results(self):
        for result in self.report["rounds"]:
            self.assertEqual(result["chosen"], max(result["scores_on_other_pairs"], key=result["scores_on_other_pairs"].get))
        saved = json.loads((base.SAVED / "five_second_metrics.json").read_text(encoding="utf-8"))["metrics"]
        self.assertAlmostEqual(self.report["decisions"]["CNN"]["5 s"]["macro_f1"], saved["macro_f1"], places=12)


if __name__ == "__main__":
    unittest.main()
