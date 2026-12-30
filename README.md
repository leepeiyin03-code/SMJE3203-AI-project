# CNC tool wear detection: Leaky ReLU CNN

The **current best recorded five-second monitoring candidate** is the nine-signal
CNN with **Leaky ReLU slope 0.01 and mean pooling**. The original ReLU CNN remains
as a reference. Both are development models, not independently validated deployment
models. Discarded experiments are summarized in `Results/experiment_history.json`.

## Saved model and results

- `Results/best_model.json`: selected recipe, input shape, metrics and limitations.
- `Results/leaky_relu_cnn/reference/`: selected saved fold models, scalers, scores,
  monitoring updates, metrics and comparison with ReLU.
- `Results/original_cnn/reference/`: unchanged original ReLU baseline.
- `Results/experiment_history.json`: compact record of discontinued experiments.

The selected reference comes from grouped run `20261230T105442507770Z`. Its five
fold model files and all 849 window predictions are preserved without retraining.
Each fold contains three seed members. These are **five held-out-fold ensembles**,
not one model fitted to all development runs.

## Architecture and inputs

```text
10 consecutive readings x 9 signals (one nominal second)
  -> valid Conv1D: 4 filters, kernel 3, stride 1
  -> Leaky ReLU: z if z > 0, otherwise 0.01*z
  -> mean across 8 time positions: 4 pooled values
  -> sigmoid: one Worn score
```

The nine signals are current feedback, output power and output current from the
spindle (S1), X axis (X1) and Y axis (Y1). Each channel is standardized using only
training samples in that fold; saved means/scales are reused for prediction.
Three seed scores (7,21,42) are averaged. Score >= 0.50 means Worn. Scores are not
established calibrated probabilities.

Recipe: Adam learning rate 0.003, batch size 64, alpha 0.1, equal class weights,
Leaky ReLU negative slope 0.01, mean pooling. Stage, feed rate, clamp pressure and
identifiers are not direct inputs. Stage is used to construct valid windows.

## Recorded performance

All monitoring rows below use the same 240 scored five-second development updates.

| Model | Accuracy | Balanced accuracy | Macro F1 | Unworn recall | Worn recall | False alarms | Missed Worn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ReLU | 75.8% | 75.8% | 0.757 | 68.9% | 82.6% | 37 | 21 |
| Selected Leaky ReLU | **77.5%** | **77.4%** | **0.774** | **70.6%** | **84.3%** | **35** | **19** |

Leaky ReLU corrected five decisions and spoiled one: four more correct updates.
Coverage is unchanged: 240/262 active intervals (91.6%), with 22 abstentions.
Experiment 13 remains difficult: 17 missed Worn updates out of 33 for both models.
This small gain on repeatedly examined development data is not proof of better
performance on new machines or runs.

On the 849 individual one-second outer windows, Leaky ReLU has accuracy 66.8%,
balanced accuracy 66.8%, macro F1 0.667, Unworn recall 60.5% and Worn recall 73.2%.
The original ReLU window macro F1 is 0.672. Window and monitoring results describe
different observations; monitoring output drove the current selection.

## Run manually

From the repository root:

```powershell
python -m pip install -r Program\requirements-cnn.txt
# Rebuild only if generated data is absent; original cleaning rules are unchanged.
python Program\prepare_clean_dataset.py --window-samples 10 --output Dataset\cleaned_10
# Launch training only when you choose to retrain the selected recipe.
python Program\train_leaky_cnn.py --run
```

Training saves new timestamped outputs under `Results/leaky_relu_cnn/grouped_runs`.
The selected `reference` is never overwritten. Inside `Program`, omit `Program\`.

Saved monitoring evaluation (no training):

```powershell
python Program\evaluate_cnn_updates.py
python Program\compare_cnn_updates.py
```

Both default to the selected Leaky ReLU reference; the comparison uses the original
ReLU reference. To evaluate a new run, pass its exact directory with `--results`
to the evaluator, then pass the evaluator output with `--candidate` to the comparison.
`train_temporal_cnn.py --train` also defaults to Leaky ReLU, but performs a separate
single-validation-split run; it does not reproduce grouped development results.
`compare_cnn.py --run` reproduces the original ReLU protocol for baseline work.

## Data and evaluation rules

Raw readings are collected at a nominal 0.1-second interval. Preparation keeps
completed experiments and active Layer 1/2/3 Up/Down stages, applies existing
numeric and quality rules, and produces non-overlapping 10-reading windows.
Windows never cross stage boundaries or removed-data gaps. No padding or gap
interpolation is used. Existing raw and generated datasets are preserved locally;
generated datasets are ignored by Git and can be rebuilt after cloning.

Original splits: train 1/2/3/6/8/12/14/15 (597 windows), validation 9/11/13
(286), test 10/17/18 (285). Grouped development evaluation holds out pairs
(1,6), (2,8), (3,15), (11,13), (12,14). Experiment 9 is training-only in this
procedure; ten outer-held experiments contribute 849 scored windows.

For each outer pair, inner folds select epochs from 40/100/200/300 by macro F1,
balanced accuracy and then fewer epochs. Each fold fits its own scaler. Outer
held-out data do not select their own training duration. No test recordings or
test feature tables are opened by the retained trainers/evaluators.

Every five seconds, monitoring averages completed-window scores in `(tick-5,tick]`.
It uses no future samples, stale carry-forward or interpolation. Updates with no
recent score abstain. Means may combine stages. Inactive and beyond-recording
boundary ticks are excluded from active monitoring metrics.

Hyperparameters were examined repeatedly on development data, and existing test
results were inspected earlier. Further claims need fresh independent runs.
Windows within a run are correlated; adding windows does not add independent tools.

## Files

`Program/cnn_core.py` provides shared scaler, optimizer and CSV helpers.
`Program/train_temporal_cnn.py` implements ReLU/Leaky ReLU with mean pooling.
`Program/train_leaky_cnn.py` fixes the selected grouped recipe explicitly.
`Program/prepare_clean_dataset.py` and `Program/README.md` document preparation.
Cleanup details are retained in `Results/cleanup_manifest.json`.

## Dataset credit

*CNC Mill Tool Wear*, University of Michigan SMART Lab, published by Sharon Sun:
<https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>.
Source documentation remains in `Dataset/README.txt`.
