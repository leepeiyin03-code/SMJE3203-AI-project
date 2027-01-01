"""Toy checks only. No CNC data or model fitting required."""
import unittest

import numpy as np

from prepare_milling_cnn import CHANNELS, FRAME_MS, sequence
from train_milling_cnn import forward, gradients, initialize, pass_history, prepare_fold, regression_error


class MillingCNNTests(unittest.TestCase):
    def test_wear_penalty(self):
        wear = np.array([109.9, 110, 120, 130, 130.1, 120, 120])
        target = (wear - 80) / 20
        scores = target + np.array([-1., -1., -2., -1., -1., 1., 0.])
        np.testing.assert_allclose(regression_error(scores, target, wear), scores - target)
        weighted = regression_error(scores, target, wear, weighted=True)
        np.testing.assert_allclose(weighted, [-1, -1.5, -3, -1.5, -1, 1, 0])

    def test_clocks_and_incomplete_tail(self):
        for source, (rate, channels) in CHANNELS.items():
            n = rate * FRAME_MS // 1000
            signal = np.arange(2 * n + 1, dtype=float)
            group = {"time_" + source: signal[None, :] / rate}
            for channel in channels:
                group[channel] = signal[None, :]
            values = sequence({"signals_" + source: group}, source)
            self.assertEqual(values.shape, (2, 2 * len(channels)))
            np.testing.assert_allclose(values[:, 0], [(n - 1) / 2, (3 * n - 1) / 2])
            self.assertAlmostEqual(values[0, 1], np.linalg.norm(signal[:n]) / np.sqrt(n), places=4)

    def setUp(self):
        rng = np.random.default_rng(4)
        self.series = {name: [rng.normal(size=(6 + i % 3, 2 * len(channels))) for i in range(5)]
                       for name, (_, channels) in CHANNELS.items()}
        self.ids = np.arange(5)
        self.branches, self.time, self.scalers = prepare_fold(self.series, self.ids.astype(float), self.ids[:4])
        self.params = initialize(self.branches, rng)

    def test_held_tool_and_padding(self):
        np.testing.assert_allclose(self.scalers["time_mean"], [1.5])
        expected, _ = forward(self.params, self.branches, self.time, self.ids)
        for name, (windows, mask) in self.branches.items():
            np.testing.assert_allclose(self.scalers[name + "_mean"], np.concatenate(self.series[name][:4]).mean(0))
            windows[~mask] = 1000
            windows[-1] += 500
        changed, _ = forward(self.params, self.branches, self.time, self.ids)
        np.testing.assert_allclose(expected[:4], changed[:4])

    def test_pass_boundaries(self):
        rows = [dict(machine=1, tool=t, run=r) for t, r in
                [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 8), (2, 1)]]
        history = pass_history(rows, 5)
        np.testing.assert_array_equal(history[1], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(history[5], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(history[6], [6] * 5)
        np.testing.assert_array_equal(history[7], [7] * 5)

    def test_shared_filters(self):
        rows = [dict(machine=1, tool=1, run=i + 1) for i in self.ids]
        history = pass_history(rows, 5)
        params = initialize(self.branches, np.random.default_rng(8), 5)
        ids = np.array([3, 1, 2])

        def predict():
            return forward(params, self.branches, self.time, ids, history)

        values, state = predict()
        for patches, _ in self.branches.values():
            patches[4] += 1000
        np.testing.assert_allclose(predict()[0], values)
        derivatives = gradients(params, state, values - ids)
        for parameter, grad in zip(params.values(), derivatives, strict=True):
            index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            old = parameter[index]
            parameter[index] = old + 1e-6
            plus = np.mean((predict()[0] - ids) ** 2)
            parameter[index] = old - 1e-6
            minus = np.mean((predict()[0] - ids) ** 2)
            parameter[index] = old
            self.assertAlmostEqual((plus - minus) / 2e-6, grad[index], places=5)

    def test_regression_backpropagation(self):
        def loss():
            estimates, _ = forward(self.params, self.branches, self.time, self.ids)
            return np.mean((estimates - self.ids) ** 2)

        estimates, state = forward(self.params, self.branches, self.time, self.ids)
        derivatives = gradients(self.params, state, estimates - self.ids)
        for parameter, grad in zip(self.params.values(), derivatives, strict=True):
            for index in np.ndindex(parameter.shape):
                old = parameter[index]
                parameter[index] = old + 1e-6
                plus = loss()
                parameter[index] = old - 1e-6
                minus = loss()
                parameter[index] = old
                self.assertAlmostEqual((plus - minus) / 2e-6, grad[index], places=5)


if __name__ == "__main__":
    unittest.main()
