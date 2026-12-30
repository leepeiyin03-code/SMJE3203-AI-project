"""Check that our model is tested on the same terms as the CNN, with nothing leaking in."""
import csv
import json
import unittest

import numpy as np

import train_our_model as ours


class OurModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ours.load()
        cls.report = json.loads((ours.OUTPUT / "comparison.json").read_text(encoding="utf-8"))

    def test_final_test_recordings_are_absent(self):
        self.assertFalse(set(self.data["runs"]) & ours.FINAL_TEST)
        self.assertEqual({a["run"] for a in self.data["answers"]}, {run for pair in ours.PAIRS for run in pair})

    def test_cnn_scores_match_the_teams_saved_results(self):
        saved = json.loads((ours.SAVED / "five_second_metrics.json").read_text(encoding="utf-8"))["metrics"]
        self.assertEqual(self.report["answers"]["cnn"]["confusion_matrix"], saved["confusion_matrix"])
        self.assertAlmostEqual(self.report["answers"]["cnn"]["macro_f1"], saved["macro_f1"], places=12)
        windows = json.loads((ours.SAVED / "comparison.json").read_text(encoding="utf-8"))["models"]["temporal_cnn"]["aggregate"]
        self.assertEqual(self.report["windows"]["cnn"]["confusion_matrix"], windows["confusion_matrix"])

    def test_context_never_uses_later_or_other_recordings(self):
        changed = ours.read_csv(ours.DATA / "train_features.csv")
        runs, x = self.data["runs"], self.data["x"][1]
        ends = np.array([int(row["end_sample"]) for row in changed + ours.read_csv(ours.DATA / "validation_features.csv")])
        for i in range(0, len(runs), 97):
            used = [j for j in range(len(runs)) if runs[j] == runs[i] and ends[i] - ours.UPDATE < ends[j] <= ends[i]]
            np.testing.assert_allclose(self.data["x"][5][i], x[used].mean(axis=0))

    def test_left_out_pairs_are_not_trained_on(self):
        seen = []

        class Recorder:
            def fit(self, x, y):
                seen.append(len(y))
                return self

            def predict_proba(self, x):
                return np.full((len(x), 2), 0.5)

        ours.CANDIDATES["recorder"] = (1, lambda seed: Recorder(), (0,))
        try:
            for pair in ours.PAIRS:
                ours.fit("recorder", self.data, [pair])
                self.assertEqual(seen[-1], int(np.sum(~np.isin(self.data["runs"], pair))))
        finally:
            del ours.CANDIDATES["recorder"]

    def test_choice_uses_only_the_other_pairs(self):
        for result in self.report["rounds"]:
            scores = result["scores_on_other_pairs"]
            self.assertEqual(result["chosen"], max(scores, key=scores.get))

    def test_saved_answers_give_the_reported_score(self):
        with (ours.OUTPUT / "answers.csv").open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 240)
        result = ours.metrics([int(r["actual"]) for r in rows], [float(r["our_score"]) for r in rows])
        self.assertEqual(result["confusion_matrix"], self.report["answers"]["ours"]["confusion_matrix"])


if __name__ == "__main__":
    unittest.main()
