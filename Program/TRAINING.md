# ANN training and dashboard model

`train_ann.py` trains small neural networks on the existing prepared CNC windows
and exports the selected ensemble for browser inference. It does not require an
OpenAI API key or any paid AI service. All model fitting runs locally.

## Setup and run

The completed run used the already installed NumPy 2.3.5 runtime, with no package
downloads. From the repository folder on this computer:

```powershell
$annPython = 'C:\Users\ACER\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
& $annPython Program\prepare_clean_dataset.py
& $annPython Program\train_ann.py
& $annPython -m unittest discover -s Program -p "test_*.py" -v
```

For another computer, install NumPy with `python -m pip install -r
Program/requirements-ann.txt`, then use that Python to run the same scripts.
NumPy is the only third-party dependency. The neural-network gradients, Adam
optimizer, scaler, logistic baseline and metrics are implemented directly in
`train_ann.py` and checked by unit tests. Python and NumPy versions are recorded
in generated metadata. The requirements file allows compatible releases.
JSON and CSV results can be retained for review. Run preparation again if source
data or cleaning rules change. A normal training run replaces its named results.

## Data and inputs

The current default dataset has 505 windows, each containing 20 consecutive
controller readings. There are 257 training windows from eight experiments,
125 validation windows from three experiments, and 123 test windows from three
experiments. Entire experiments remain in one split. Labels are unworn = 0,
worn = 1. These window labels are inherited from the experiment.

Only named sensor-statistic features from `feature_manifest.json` enter models.
IDs, experiment outcomes, target duplicates and operating-context columns are
excluded. Each candidate's scaler learns its mean and scale from training windows
only. Validation and test data receive those saved transformations.

## Planned candidate comparison

| Candidate | Inputs | Hidden layer |
| --- | ---: | ---: |
| Compact ANN | 36 current/power statistics | 8 ReLU neurons |
| Compact ANN | 36 current/power statistics | 16 ReLU neurons |
| Extended ANN | 116 training-nonconstant statistics | 8 ReLU neurons |

Every ANN has one sigmoid output. Training uses Adam, learning rate 0.003,
batch size 32 and L2 `alpha=0.01`. Its penalty is `alpha / (2*n_train)` times
the sum of squared weights; biases are not penalized. Each configuration is trained
with the same three fixed random seeds: 7, 21 and 42.

Training performs shuffled mini-batch updates for one epoch at a time, with a maximum of 300
epochs by default. It monitors log loss on the explicit validation experiments.
Patience is 30 epochs without an improvement of at least 0.0001. The model state
from the minimum validation-loss epoch is restored. No randomly carved-out
validation subset is used. Adam moments and the timestep persist across batches
and epochs. Hidden weights use He initialization; output weights use variance
`1 / hidden_units`. Binary cross-entropy and sigmoid are evaluated stably.
The plotted training and validation losses are predictive binary log loss;
the plotted training loss does not include the L2 penalty.

Select the configuration with the highest mean validation macro F1 across the
three seeds. Ties are resolved by mean validation balanced accuracy, then fewer
parameters. The deployed model averages the probabilities from all three seeds
of that selected configuration. It does not choose the luckiest seed. A fixed
probability threshold of 0.5 converts the score into a worn/unworn prediction.

A fixed logistic-regression baseline uses the 36 compact features, its own
training-only scaler, L2 strength 1.0 (penalty `1 / (2*n_train)` times squared
weights) and 1,000 full-batch Adam epochs. It never uses validation loss to stop.
It helps determine whether the neural network
provides an advantage over a simpler classifier.

Test scores are computed only after the ANN configuration is selected. Only
the selected ensemble and predefined logistic baseline are evaluated on test
data. No candidate architecture, seed or threshold is chosen using test scores.
Once those scores have been inspected, do not change settings to improve them
and continue describing the same test set as untouched.

## Generated outputs

`Results/` contains:

- `dashboard-data.json`: complete dashboard payload, model coefficients/scaler,
  all 505 prepared window inputs and predictions, candidate validation results,
  selected training curves and per-experiment summaries.
- `metrics.json`: run configuration, package versions, input hashes, candidate
  validation scores and selected/baseline metrics for all splits.
- `per-experiment.json`: window-level accuracy and aggregate model probability
  by experiment. The aggregate prediction is the thresholded average probability.
- `predictions.csv`: predicted labels and probabilities with source window IDs.
- `model.npz`: numeric scaler and selected ensemble parameters, feature names and
  baseline parameters. Load with NumPy and `allow_pickle=False`.

The portable model uses feature values in the exact exported feature order,
followed by the saved scaler, dense ReLU hidden layer and sigmoid output. It
averages the three member probabilities. The training script independently
checks scalar exported-weight inference against the vectorized NumPy probabilities
for every window and refuses to export if the maximum difference exceeds 1e-10.
The browser dashboard can repeat the same inference without a backend.

## Interpreting results

The first completed run selected the **36-input, 16-hidden-neuron ANN** configuration.
Its deployed prediction averages the three seed members:

| Split | Accuracy | Balanced accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Train | 86.38% | 86.61% | 0.8638 |
| Validation | 69.60% | 70.31% | 0.6936 |
| Test | 60.98% | 52.32% | 0.4306 |

The test confusion matrix is `[[3,47],[1,72]]`. The model identifies most worn
windows but incorrectly flags 47 of 50 unworn windows as worn. In particular,
unworn test experiment 17 has only 6% window accuracy. This is a working first
model and dashboard, not evidence of reliable generalization. The logistic
baseline's test accuracy is 57.72%, balanced accuracy 51.47%, and macro F1 0.4808;
the ANN has higher ordinary accuracy but lower macro F1 than that baseline.
The generated JSON results remain authoritative if the run is repeated.

Accuracy is the fraction of correctly labelled windows. Balanced accuracy gives
equal importance to the two classes. Macro F1 averages unworn-class and worn-class
F1. Precision, recall and the unqualified `f1` field refer to worn tools (class 1).
Confusion matrices use rows = true class and columns = predicted class, with
class order `[unworn, worn]`: `[[TN, FP], [FN, TP]]`.

The displayed worn probability is an uncalibrated model score, not a measured
percentage of physical tool wear. A confident wrong prediction is possible.
The 3D machine in the dashboard illustrates the selected prediction and is not
a live connection to a CNC machine.

There are only 14 independent completed experiments, including eight training
runs. Windows from a run are correlated; 505 windows are not 505 independent
experiments. The spindle-speed cleaning threshold of 40 is a heuristic. This
first experiment uses one fixed validation split to choose the model. The pair
test below checks that model on more experiments. Report per-experiment results and acknowledge any
gap between validation and test performance. Stronger evidence requires more
independent runs or a separately collected external dataset.

## Testing the ANN on five pairs of experiments

```powershell
python Program/validate_ann.py
```

One validation split gives one score, which depends on the three experiments in it.
This script holds out one unworn and one worn experiment at a time, cut with the
same feed rate and clamp pressure, and trains the selected ANN on the other nine
development experiments. The pairs are (1, 6), (2, 8), (3, 15), (11, 13) and (12, 14).
Experiment 9 has no matching partner, so it is only trained on. Experiments 10, 17
and 18 are never predicted. Results go to `Results/ann-validation.json` and `.csv`.
The saved model and dashboard data are not changed.

| Model | Macro F1 | Worn recall | Experiments correct |
| --- | ---: | ---: | ---: |
| ANN, 19 epochs | 0.676 | 0.642 | 7 of 10 |
| ANN, 100 epochs | 0.683 | 0.620 | 7 of 10 |
| ANN, 300 epochs | 0.667 | 0.609 | 7 of 10 |
| Logistic regression | 0.595 | 0.547 | 5 of 10 |

- The ANN beats logistic regression here, but misses the targets of 0.85 macro F1
  and 0.90 worn recall.
- Training for longer makes almost no difference.
- 19 epochs is the median best epoch of the three saved networks. It was chosen
  using experiments 9, 11 and 13, so the (11, 13) score may be slightly optimistic.

### Does clamp pressure explain experiment 17?

Experiments 17 and 18 were cut at 2.5 bar. Every other experiment used 3 or 4 bar,
so the ANN never trained on that pressure. To test whether an unseen pressure causes
errors, the script scores each pair twice, with the same number of training
experiments: once without that pair's pressure in training, and once with it.

| Pair's clamp pressure | Average macro F1 | Average worn recall |
| --- | ---: | ---: |
| Not in training | 0.488 | 0.305 |
| In training | 0.461 | 0.378 |

**This does not support clamp pressure as the cause.** Having the pressure in training
did not raise macro F1. The check is small (four or seven training experiments, and
only 3 and 4 bar), so it does not rule the cause out either. Report the 2.5 bar
difference as a limit of the test, not as the reason for the errors.
