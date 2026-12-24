"""Verify saved ANN artifacts against source features and portable inference."""

import json
import unittest

import numpy as np

from train_ann import (ROOT, FORBIDDEN_FEATURES, Adam, ann_loss_gradients, load_data,
                       matrix, metrics, portable_probability, sigmoid, validate_features)


class ANNArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.rows = load_data(ROOT / "Dataset" / "cleaned")
        cls.payload = json.loads((ROOT / "Results" / "dashboard-data.json").read_text(encoding="utf-8"))
        cls.saved = np.load(ROOT / "Results" / "model.npz", allow_pickle=False)

    def test_scaler_fitted_only_on_training_inputs(self):
        features = self.saved["features"].tolist()
        training = matrix(self.rows["train"], features)
        np.testing.assert_allclose(self.saved["mean"], training.mean(axis=0), rtol=1e-12)
        expected_scale = training.std(axis=0, ddof=0)
        expected_scale[expected_scale == 0] = 1
        np.testing.assert_allclose(self.saved["scale"], expected_scale, rtol=1e-12)
        self.assertEqual(self.payload["metadata"]["scaler_fit_split"], "train")
        self.assertFalse(self.payload["metadata"]["test_used_for_selection"])
        self.assertFalse(set(features) & FORBIDDEN_FEATURES)

    def test_portable_predictions_match_saved_numpy_model_and_windows(self):
        portable = self.payload["model"]
        windows = self.payload["windows"]
        values = np.asarray([window["features"] for window in windows], dtype=float)
        standardized = (values - self.saved["mean"]) / self.saved["scale"]
        member_probabilities = []
        for index in range(3):
            hidden = np.maximum(standardized @ self.saved[f"member_{index}_w1"]
                                + self.saved[f"member_{index}_b1"], 0)
            logits = hidden @ self.saved[f"member_{index}_w2"] + self.saved[f"member_{index}_b2"]
            member_probabilities.append(sigmoid(logits).ravel())
        numpy_probability = np.mean(member_probabilities, axis=0)
        portable_probability_values = [portable_probability(portable, row) for row in values]
        np.testing.assert_allclose(portable_probability_values, numpy_probability, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose([row["probability"] for row in windows], numpy_probability,
                                   atol=1e-12, rtol=1e-12)
        self.assertEqual(len(windows), sum(len(subset) for subset in self.rows.values()))

    def test_metrics_confusion_counts_and_input_provenance(self):
        windows = {window["id"]: window for window in self.payload["windows"]}
        for split, rows in self.rows.items():
            self.assertEqual(sum(map(sum, self.payload["selected"]["metrics"][split]["confusion_matrix"])), len(rows))
            self.assertEqual(sum(map(sum, self.payload["baseline"]["metrics"][split]["confusion_matrix"])), len(rows))
            for row in rows:
                saved = windows[row["window_id"]]
                self.assertEqual(saved["split"], split)
                self.assertEqual(saved["label"], int(row["tool_worn"]))
                self.assertEqual(saved["experiment_id"], int(row["experiment_id"]))
                self.assertEqual(saved["features"], [float(row[name]) for name in self.saved["features"]])

    def test_feature_validation_rejects_label_and_metadata_leakage(self):
        with self.assertRaises(ValueError):
            validate_features(["tool_worn"])
        with self.assertRaises(ValueError):
            validate_features(["experiment_id", "S1_CurrentFeedback__mean"])
        with self.assertRaises(ValueError):
            validate_features(["S1_CurrentFeedback__mean", "S1_CurrentFeedback__mean"])

    def test_backpropagation_matches_finite_difference_gradient(self):
        values = np.asarray([[0.5, -0.2], [1.0, 0.3], [-0.4, 0.6]])
        y = np.asarray([0, 1, 1])
        parameters = [np.asarray([[0.2, -0.4], [0.3, 0.1]]), np.asarray([0.7, -0.5]),
                      np.asarray([[0.4], [-0.3]]), np.asarray([0.1])]
        _, analytical = ann_loss_gradients(values, y, parameters, alpha=0.01, training_size=11)
        epsilon = 1e-6
        for parameter, gradient in zip(parameters, analytical, strict=True):
            numerical = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                high, _ = ann_loss_gradients(values, y, parameters, alpha=0.01, training_size=11)
                parameter[index] = original - epsilon
                low, _ = ann_loss_gradients(values, y, parameters, alpha=0.01, training_size=11)
                parameter[index] = original
                numerical[index] = (high - low) / (2 * epsilon)
            np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-6)

    def test_adam_moments_persist_and_metrics_are_hand_checkable(self):
        parameter = np.asarray([0.0])
        optimizer = Adam([parameter], rate=0.003)
        optimizer.update([parameter], [np.asarray([1.0])])
        optimizer.update([parameter], [np.asarray([1.0])])
        self.assertEqual(optimizer.step, 2)
        self.assertAlmostEqual(float(parameter[0]), -0.006, places=8)
        self.assertAlmostEqual(float(optimizer.first[0][0]), 0.19)
        self.assertAlmostEqual(float(optimizer.second[0][0]), 0.001999)
        result = metrics(np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.9, 0.8, 0.2]))
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1"):
            self.assertEqual(result[key], 0.5)


if __name__ == "__main__":
    unittest.main()
