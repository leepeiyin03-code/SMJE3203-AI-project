"""Shared NumPy CNN utilities; no standalone ANN trainer."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def sigmoid(values):
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def binary_log_loss(y, probability):
    p = np.clip(np.asarray(probability, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


class StandardScaler:
    """Population standardization, fitted explicitly on training values only."""
    def fit(self, values):
        self.mean_ = np.mean(values, axis=0)
        self.scale_ = np.std(values, axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.n_samples_seen_ = len(values)
        return self

    def transform(self, values):
        return (np.asarray(values) - self.mean_) / self.scale_


class Adam:
    """Persistent Adam moments and timestep, with standard bias correction."""
    def __init__(self, parameters, rate=0.003):
        self.rate, self.step = rate, 0
        self.first = [np.zeros_like(parameter) for parameter in parameters]
        self.second = [np.zeros_like(parameter) for parameter in parameters]

    def update(self, parameters, gradients):
        self.step += 1
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
            if not np.isfinite(gradient).all():
                raise ValueError("Non-finite training gradient")
            self.first[index] = 0.9 * self.first[index] + 0.1 * gradient
            self.second[index] = 0.999 * self.second[index] + 0.001 * gradient * gradient
            corrected_first = self.first[index] / (1 - 0.9 ** self.step)
            corrected_second = self.second[index] / (1 - 0.999 ** self.step)
            parameter -= self.rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)
            if not np.isfinite(parameter).all():
                raise ValueError("Non-finite model parameter")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))
