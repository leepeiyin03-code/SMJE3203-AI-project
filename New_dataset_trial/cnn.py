"""Our small NumPy CNN, copied from Our_model/train_our_cnn.py, where its gradients are tested."""
import numpy as np

FILTERS, WIDTH = 8, 3
RATE, ALPHA, BATCH = 0.003, 1.0, 64


class CNN:
    """x: samples x windows x readings x signals. mask: 1 where a sample has that window."""

    def __init__(self, channels, seed):
        self.rng = np.random.default_rng(seed)
        self.p = [self.rng.normal(0, np.sqrt(2 / (WIDTH * channels)), (WIDTH * channels, FILTERS)), np.zeros(FILTERS),
                  self.rng.normal(0, np.sqrt(1 / (2 * FILTERS)), 2 * FILTERS), np.zeros(1)]
        self.m, self.v, self.step = [np.zeros_like(p) for p in self.p], [np.zeros_like(p) for p in self.p], 0

    def forward(self, x, mask):
        used = int(np.flatnonzero(mask.any(axis=0))[-1]) + 1  # skip windows that no sample has
        x, mask = x[:, :used], mask[:, :used]
        n, w, t, c = x.shape
        steps = t - WIDTH + 1
        patches = np.stack([x[:, :, i:i + WIDTH].reshape(n, w, WIDTH * c) for i in range(steps)], axis=2)
        z = patches @ self.p[0] + self.p[1]
        hidden, share = np.maximum(z, 0), (mask / mask.sum(axis=1, keepdims=True))[:, :, None]
        peak = hidden.argmax(axis=2)
        pooled = np.concatenate([hidden.mean(axis=2), hidden.max(axis=2)], axis=2)
        summary = (pooled * share).sum(axis=1)
        return summary @ self.p[2] + self.p[3], (patches, z, peak, share, summary)

    def loss_gradients(self, x, mask, y, size):
        logit, (patches, z, peak, share, summary) = self.forward(x, mask)
        error = (1 / (1 + np.exp(-logit)) - y) / len(y)
        back = error[:, None, None] * self.p[2] * share                     # samples x windows x 2 filters
        dz = np.repeat(back[:, :, None, :FILTERS] / z.shape[2], z.shape[2], axis=2)
        dz += back[:, :, None, FILTERS:] * (np.arange(z.shape[2])[None, None, :, None] == peak[:, :, None, :])
        dz *= z > 0
        gradients = [patches.reshape(-1, patches.shape[-1]).T @ dz.reshape(-1, FILTERS) + ALPHA / size * self.p[0], dz.sum(axis=(0, 1, 2)),
                     summary.T @ error + ALPHA / size * self.p[2], np.array([error.sum()])]
        loss = np.mean(np.logaddexp(0, logit) - y * logit) + ALPHA / (2 * size) * (np.sum(self.p[0] ** 2) + np.sum(self.p[2] ** 2))
        return float(loss), gradients

    def train_round(self, x, mask, y):
        order = self.rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            pick = order[start:start + BATCH]
            self.step += 1
            for i, g in enumerate(self.loss_gradients(x[pick], mask[pick], y[pick], len(y))[1]):  # Adam
                self.m[i] = 0.9 * self.m[i] + 0.1 * g
                self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
                self.p[i] -= RATE * self.m[i] / (1 - 0.9 ** self.step) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.step)) + 1e-8)

    def predict(self, x, mask):
        return 1 / (1 + np.exp(-self.forward(x, mask)[0]))
