# Temporal CNN

Current selected candidate: Leaky ReLU slope 0.01 with mean pooling.
Read [the project README](../README.md) and [training guide](TRAINING.md).

Ten raw readings from each of nine channels enter four valid convolution filters
of width three. Leaky ReLU retains 0.01 times negative filter outputs. Mean pooling
summarizes eight positions into four values, then sigmoid produces a Worn score.
Three seed scores are averaged and thresholded at 0.50. Per-channel normalization
uses training samples only. Five-second monitoring averages recent completed scores.

Saved fold exports include activation/slope in their recipe. Older original ReLU
exports omit activation and are still loaded as ReLU. Only mean pooling is retained;
mean/max pooling was not selected. Original reference models are preserved separately.
