"""Check our CNN's maths and that it is tested on the same terms as the others."""
import json
import unittest

import numpy as np

import train_our_cnn as ours
import train_our_model as base


class OurCNNTests(unittest.TestCase):
    def test_gradients_match_numerical_slopes(self):
        rng = np.random.default_rng(3)
        x, mask, y = rng.normal(size=(4, 5, 10, 9)), np.ones((4, 5)), np.array([0, 1, 1, 0])
        mask[1, 3:] = mask[2, 1:] = 0
        model = ours.CNN(9, 7)
        gradients = model.loss_gradients(x, mask, y, 20)[1]
        for p, g in zip(model.p, gradients):
            for index in list(np.ndindex(p.shape))[::7]:
                old = p[index]
                p[index] = old + 1e-6; up = model.loss_gradients(x, mask, y, 20)[0]
                p[index] = old - 1e-6; down = model.loss_gradients(x, mask, y, 20)[0]
                p[index] = old
                self.assertAlmostEqual((up - down) / 2e-6, g[index], places=6)

    def test_missing_windows_change_nothing(self):
        x, model = np.random.default_rng(1).normal(size=(2, 5, 10, 9)), ours.CNN(9, 7)
        mask = np.array([[1, 1, 0, 0, 0]] * 2)
        other = x.copy(); other[:, 2:] = 99
        np.testing.assert_allclose(model.predict(x, mask), model.predict(other, mask))

    def test_it_can_learn_a_pattern_that_averages_hide(self):
        rng = np.random.default_rng(0)
        y = np.arange(200) % 2
        x = rng.normal(0, .1, (200, 1, 10, 9))
        for i in range(200):  # same average; only the order of readings differs
            x[i, 0, :, 0] += np.tile([1, -1], 5) if y[i] else np.repeat([1, -1], 5)
        model = ours.CNN(9, 7)
        for _ in range(60):
            model.train_round(x, np.ones((200, 1)), y)
        self.assertGreater(np.mean((model.predict(x, np.ones((200, 1))) >= .5) == y), .98)

    def test_context_and_final_test(self):
        data = ours.load()
        self.assertFalse(set(data["runs"]) & base.FINAL_TEST)
        self.assertLessEqual(max(map(len, data["recent"])), ours.MOST)
        for i, group in enumerate(data["recent"]):
            self.assertIn(i, group)
            self.assertEqual(set(data["runs"][group]), {data["runs"][i]})
            self.assertLessEqual(max(group), i)

    def test_report(self):
        report = json.loads((base.OUTPUT / "our_cnn.json").read_text(encoding="utf-8"))
        saved = json.loads((base.SAVED / "five_second_metrics.json").read_text(encoding="utf-8"))["metrics"]
        self.assertAlmostEqual(report["decisions"]["Lee's CNN"]["5 s"]["macro_f1"], saved["macro_f1"], places=12)
        for result in report["rounds"]:
            scores = result["scores_on_other_pairs"]
            self.assertEqual("{}, {} rounds".format(*result["chosen"]), max(scores, key=scores.get))


if __name__ == "__main__":
    unittest.main()
