# CNC tool wear dataset preparation

Use `Dataset/cleaned/window_features.csv` for the new window-based worn/unworn
classification experiment. `prepare_clean_dataset.py` creates it from the original
University of Michigan SMART Lab files in `Dataset`. Raw data and the original
`Dataset/README.txt` are preserved. The older `prepare_features_csv.py` script is kept
as the three-signal baseline.

## Run

Python 3.10 or newer is required. No third-party packages are needed.
From the repository folder:

```powershell
python Program/prepare_clean_dataset.py
python -m unittest discover -s Program -p "test_clean_dataset.py" -v
```

Paths default to the directory containing the script's parent, so the script can
also be called from another working directory. Rerunning replaces only its named
generated output files. To choose other inputs, output location or window size:

```powershell
python Program/prepare_clean_dataset.py --dataset Dataset --output Dataset/cleaned_1s --window-samples 10
python Program/prepare_clean_dataset.py --include-incomplete --output Dataset/cleaned_all_runs
```

The second command is an optional sensitivity analysis. Do not combine those
outputs with the default outputs: they contain overlapping source observations.
No scaling, feature selection based on labels, imputation, oversampling or model
training happens in this script.

## Cleaning decisions

1. Join each experiment to its label, feed rate and clamp pressure in `train.csv`.
   Validate all 18 unique experiment IDs and consistent sensor schemas.
2. By default, use the 14 completed experiments. Exclude incomplete experiments
   4, 5, 7 and 16 because interrupted/clamping-failure runs may introduce another
   source of variation. This changes the population to completed machining runs.
   `--include-incomplete` allows their valid cutting portions to be examined
   separately; completion itself is never a model input.
3. Retain only `Layer 1/2/3 Up/Down` cutting stages. Exclude preparation,
   repositioning and other stages. Trim whitespace and standardize stage spelling.
4. Parse every original numeric column. Reject malformed rows and missing,
   nonnumeric, NaN or infinite readings. Do not fill missing values with zero.
5. Exclude cutting rows where `M1_CURRENT_FEEDRATE == 50` OR
   `X1_ActualPosition == 198`, using the warning in the original README. These
   are heuristic quality exclusions, not proof that every excluded reading is
   faulty. The raw source remains available for reviewing this policy.
   Also exclude rows where `S1_ActualVelocity < 40`. The spindle cuts at about 53,
   so these rows were recorded while it was stopped or still speeding up. This is
   our own rule; it removes 40 more rows than the two README rules alone.
6. Audit `M1_CURRENT_PROGRAM_NUMBER != 0` without excluding those rows. Although
   the source README also flags this condition, program number 1 dominates almost
   all experiments. Applying it as an exclusion would eliminate nearly all data.
   Program numbers are not model inputs. No undocumented unit corrections are made.
7. Keep repeated sensor values because equal consecutive readings can be valid
   time-series observations. Do not remove statistical outliers automatically:
   large variations could be part of the wear signal.

The audit counts exclusions in order. `suspect_rows` counts the union of the
feed-rate, X-position and spindle-speed rules; their individual flag counts can overlap.
`flag_program_nonzero` is counted on numeric-valid cutting rows before suspect
exclusion. Excluded incomplete runs are counted separately and not quality-screened.

## Window construction

The source README reports one reading per 100 ms. The default window has **20
consecutive samples**, treated as a **2-second acquisition window**. This is an
assumption from the source documentation, not a duration checked against actual
timestamps. The elapsed time between its first and last sample would be 1.9 s.

Windows do not overlap and never cross an experiment, machining stage or removed
row. A quality exclusion creates a gap and restarts the window. After every
continuous segment, discard its remaining fewer-than-20 samples from the window
table, but keep them in `cleaned_readings.csv`. No padding or interpolation is used.
`sample_index`, `start_sample` and `end_sample` refer to zero-based data row indices
in the original experiment CSV, excluding the header.

## Features and labels

The script summarizes **19 measured signals**:

- X1, Y1, Z1 and S1: `CurrentFeedback`, `OutputCurrent`, `ActualVelocity` and
  `ActualAcceleration` (16 signals).
- X1, Y1 and S1: `OutputPower` (3 signals). Z1 power is absent from the source.

It also derives **12 tracking-error signals**: commanded minus actual position,
velocity and acceleration for each of X1, Y1, Z1 and S1. These are candidate
features to evaluate, not established indicators of tool wear.

For each of these 31 signals, calculate four statistics, giving **124 candidate
numeric sensor features**. Column names are `signal__statistic`.

| Statistic | Definition for N samples x |
| --- | --- |
| `mean` | sum(x) / N |
| `std` | Population standard deviation: sqrt(sum((x - mean)^2) / N) |
| `rms` | Root mean square: sqrt(sum(x^2) / N) |
| `ptp` | Peak-to-peak: max(x) - min(x) |

All four retain the source signal's units. Raw column names and numeric values
are retained as supplied. Some unit descriptions in the source README appear
inconsistent; verify them before making physical interpretations. These are
low-rate CNC controller measurements, not high-frequency vibration recordings.

`feature_manifest.json` explicitly lists the candidate inputs, constants observed
only in training, and recommended nonconstant sensor columns. All candidate
columns remain in CSVs for reproducibility. The default data has **116 nonconstant
sensor features** after excluding 8 training-constant columns. Nonconstant does
not mean useful: compare smaller feature sets during training validation.

The manifest also lists `compact_sensor_features`: 36 features from the current and
power signals of X1, Y1 and S1. These relate most directly to cutting load, and a
smaller set suits a dataset with only 14 runs.

| Columns | How to use |
| --- | --- |
| `tool_worn` | Target: unworn = 0, worn = 1 |
| `tool_condition` | Readable duplicate of the target; exclude from inputs |
| `feedrate`, `clamp_pressure`, `machining_process` | Optional context inputs; compare sensor-only with sensor-plus-context models. One-hot encode stage if included. |
| `experiment_id`, `split`, `window_id`, `start_sample`, `end_sample`, `n_samples` | Metadata for grouping and tracing; exclude from model inputs |

The label describes the entire experiment's tool condition. Windows inherit that
label; they do not have separately measured wear amounts. The constant material
`wax` adds no information. Completion and visual-inspection outcomes are excluded
from inputs. Absolute positions, command values and controller program/sequence
numbers remain in cleaned readings for traceability, but are not directly included
in the default window features.

## Splits and current output

The fixed experiment assignments preserve the earlier baseline's evaluation sets.
They were not selected using model scores. Validation has the matching unworn/worn
pair 11/13 and test has 17/18, with additional worn runs 9 and 10 respectively.

| Split | Experiment IDs | Unworn windows | Worn windows | Total |
| --- | --- | ---: | ---: | ---: |
| Train | 1, 2, 3, 6, 8, 12, 14, 15 | 134 | 123 | 257 |
| Validation | 9, 11, 13 | 59 | 66 | 125 |
| Test | 10, 17, 18 | 50 | 73 | 123 |
| Total | 14 completed experiments | 243 | 262 | 505 |

Default output: **12,522 clean cutting readings and 505 complete windows**.
Counts change when parameters, raw files or inclusion policies change. The generated
audit and manifest are authoritative for each run. In particular, experiment 2
loses many readings under the source heuristics and contributes only 3 windows. In
814 of its 859 README-flagged rows the spindle was off, so they are not usable cutting data.

One-second windows (`--window-samples 10`) give 1,168 windows, including more from
experiment 2. In an exploratory check on worn/unworn pairs left out of training, a
16-unit ANN on the compact features scored macro F1 0.64 with 1 s windows and 0.71
with 2 s windows, so 2 s remains the default. The test experiments were not used.

## Output files

Files are written under `Dataset/cleaned/` by default:

- `cleaned_readings.csv`: all 47 original numeric measurement/controller columns,
  standardized cutting stage, target, source row index and experiment context.
- `window_features.csv`: combined feature table with target and split metadata.
- `train_features.csv`, `validation_features.csv`, `test_features.csv`: identical
  schema, restricted to each fixed split. Do not train on the combined CSV without
  first filtering by split.
- `cleaning_audit.csv`: per-experiment exclusions, flags, remaining readings,
  discarded window tails and window counts.
- `split_summary.csv`: class counts and contributing experiments per split.
- `feature_manifest.json`: feature lists, label mapping, configuration, counts
  and SHA-256 hashes of source CSV files for reproducibility.

## Training and evaluation

Load the explicitly listed `recommended_sensor_features` from the manifest as X,
and `tool_worn` as y. Do not automatically use every numeric CSV column. First
compare this sensor-only model with the earlier three-signal baseline; then
evaluate the optional context columns. Operating conditions can confound wear
prediction, so check performance by feed rate and clamp pressure too.

Fit scaling, categorical encoding and any feature selection on training data
only, preferably inside a model pipeline. Tune against validation and keep the
test set for final evaluation. If cross-validating training data, group by
`experiment_id` so readings/windows from the same run never appear on both sides.
Do not randomly divide windows across training and testing.

Report balanced accuracy, worn-class precision/recall, macro F1, confusion matrix
and results per held-out experiment. Avoid letting longer runs dominate the
interpretation: report experiment-level results as well as window-level metrics.

This preparation adds temporal summaries and broader sensor coverage. It has not
been shown to improve accuracy yet. There are only 14 independent completed runs,
including just 8 for training. Windows from a run remain correlated and do not
create additional independent experiments. With this sample size, 116 inputs may
still be excessive; start with simple regularized models or a compact feature
subset and compare using grouped validation. New independent experiments would
provide stronger evidence than simply adding more columns or overlapping windows.

Evaluation references:
[grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
and [avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html).
