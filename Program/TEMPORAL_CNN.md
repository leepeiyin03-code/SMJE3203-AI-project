# Original temporal CNN

The supported model is documented in [the project README](../README.md) and [training guide](TRAINING.md).

Inputs are ordered raw sensor readings reconstructed from the exact source intervals in `Dataset/cleaned_10`. Nine channels are standardized using training samples only. The model is valid Conv1D (4 filters, width 3), ReLU, temporal mean pooling and sigmoid output. Three seeds are averaged at threshold 0.50. Original class weights are equal.

The saved reference contains five outer-fold model/scaler sets plus predictions and metrics. They remain unchanged; no new training occurred during cleanup.
