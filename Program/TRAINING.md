# Original CNN workflow

See [the project README](../README.md) for architecture, commands, preserved results and evaluation boundaries.

- Main recipe: nine signals, one-second windows, Conv1D 4 filters/kernel 3, ReLU, temporal mean pooling, sigmoid; seeds 7/21/42, alpha 0.1, Adam 0.003, batch 64, threshold 0.50. No class weighting.
- `train_temporal_cnn.py --train`: single-validation-split training with early stopping.
- `compare_cnn.py --run`: grouped development training; inner folds select epochs. This is the protocol behind the retained original reference.
- `evaluate_cnn_updates.py`: saved predictions only; five-second mean monitoring decisions.

Edit settings near the top before a planned run. Commands that train must be launched manually. Original reference exports are never overwritten by these scripts. Do not tune on test data or interpret repeated development comparisons as independent confirmation.
