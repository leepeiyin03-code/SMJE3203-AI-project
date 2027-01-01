"""Pass-end milling ANN advisory. Requires NumPy and an exported ANN17 model."""
import numpy as np


class AnnMonitor:
    """Use one instance per machine and change the installation ID for each new tool."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as saved:
            self.model = dict(saved)
        self.inputs = self.model["inputs"].tolist()
        self.trigger = float(self.model["advisory_um"])
        self.reference = float(self.model["inspection_um"])
        self.hold = float(self.model["hold_seconds"])
        if len(self.inputs) != 17 or not 0 < self.trigger <= self.reference or not 0 < self.hold < np.inf:
            raise ValueError("Invalid ANN17 model or warning settings")
        self.reset()

    def reset(self):
        self.tool = None
        self.previous = None
        self.last_high = None
        self.active = False

    def update(self, tool, contact_s, estimate):
        """Refresh the advisory on every qualifying pass using cumulative cutting seconds."""
        if tool is None or not np.isfinite([contact_s, estimate]).all() or contact_s < 0:
            raise ValueError("Expected an installation ID, cutting time and finite wear estimate")
        if tool != self.tool:
            self.reset()
            self.tool = tool
        if self.previous is not None and contact_s <= self.previous:
            raise ValueError("Cutting time must increase within a tool")
        self.previous = contact_s
        if estimate >= self.trigger:
            self.last_high = contact_s
        active = self.last_high is not None and contact_s - self.last_high < self.hold
        started = active and not self.active
        self.active = active
        return active, started

    def predict_pass(self, tool, row):
        """Read current-pass statistics by name. No recorded wear or earlier readings required."""
        values = np.array([float(row[name]) for name in self.inputs])
        if not np.isfinite(values).all():
            raise ValueError("Invalid ANN inputs")
        model = self.model
        x = (values - model["mean"]) / model["scale"]
        predictions = []
        for seed in model["seeds"]:
            prefix = f"seed_{seed}_"
            hidden = np.maximum(0, x @ model[prefix + "w1"] + model[prefix + "b1"])
            output = hidden @ model[prefix + "w2"] + model[prefix + "b2"]
            predictions.append(output.item() * model["wear_scale"] + model["wear_mean"])
        wear = float(np.mean(predictions))
        active, started = self.update(tool, values[-1], wear)
        return dict(wear_um=wear, advisory_active=active, new_alert=started,
                    inspection_level_reached=wear >= self.reference)
