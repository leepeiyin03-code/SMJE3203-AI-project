# CNC tool wear projects

| Project | Prediction | Start here |
| --- | --- | --- |
| Milling / Mendeley | Flank wear in micrometres per pass. ANN and CNN weights, replay CSV and limitations | [Partner guide](Milling/README.md) / [Demo](Milling/demo.py) / [Dataset V3](https://doi.org/10.17632/zpxs87bjt8.3) |
| Kaggle CNC | Worn or unworn during machining. Temporal CNN on nine motor signals | [Classifier guide](#kaggle-cnc-classifier) / [Kaggle dataset](https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill) |

The milling handoff lives in `Milling/`. The original Kaggle CSVs remain in `Dataset/`.
Both projects use `Program/` for command-line scripts. The milling preparation scripts write
to `Dataset/milling_prepared/` and use separate `Results/milling_*` runs.

## Kaggle CNC classifier

# CNC tool wear detection: Leaky ReLU CNN

The selected **Leaky ReLU CNN with alpha 3.0** checks for tool wear every
five seconds. It averages available five-second scores over the last 30 seconds
of the same run. It delivered **0.8365 macro F1** on 240 scored development updates.
The project target is 0.85. The labels describe tool condition throughout a run,
so this evaluation cannot measure how quickly the system detects a new wear event.

## Saved model and results

- [Model settings and metrics](Results/best_model.json)
- [Selected fold weights, scalers and predictions](Results/leaky_relu_cnn/selected/)
- [30-second report](Results/leaky_relu_cnn/selected/monitoring_30s/comparison.json) and [decisions](Results/leaky_relu_cnn/selected/monitoring_30s/updates.csv)
- [Fixed alpha comparison](Results/leaky_relu_cnn/alpha_summary.csv) and [inner fold selection](Results/leaky_relu_cnn/inner_selection.json)
- Earlier references under `Results/leaky_relu_cnn/reference` (alpha 0.1) and `Results/original_cnn/reference` (ReLU).
- [Discontinued experiments](Results/experiment_history.json)

Each of five saved files represents a different held-out pair. Each contains three
networks and the scaler fitted for that fold. These weights reproduce development
predictions. A single deployment ensemble still needs to be fitted and validated.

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

Recipe: Adam learning rate 0.003, batch size 64, alpha 3.0, equal class weights,
Leaky ReLU negative slope 0.01, mean pooling. Stage, feed rate, clamp pressure and
identifiers are not direct inputs. Stage is used to construct valid windows.

## Recorded performance

All rows use the same 240 scored updates from ten development experiments.

| CNN | History | Accuracy | Macro F1 | Unworn recall | Worn recall | False alarms | Missed Worn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaky ReLU, alpha 3.0 | 5 s | 77.50% | 0.7742 | 72.3% | 82.6% | 33 | 21 |
| Leaky ReLU, alpha 0.1 | 30 s | 83.33% | 0.8319 | 74.8% | 91.7% | 30 | 10 |
| **Leaky ReLU, alpha 3.0** | **30 s** | **83.75%** | **0.8365** | **76.5%** | **90.9%** | **28** | **11** |

Alpha 3.0 had the highest recorded 30-second macro F1 among six fixed settings.
It made one more correct decision than alpha 0.1 overall. Experiment 13 accounted
for nine of its eleven missed Worn updates. The same development runs were used
repeatedly for tuning, so this small difference could be chance.

The CNN scored 240 of 262 active intervals (91.6% coverage). It skipped 22 without
a valid current window. Each scored update averages up to six available five-second
scores from the preceding 30 seconds, including the current score. Only 131 updates
had all six. This smoothing can delay a warning when tool condition changes.

Across the 849 individual one-second windows, alpha 3.0 reached 69.5% accuracy
and 0.6940 macro F1. The monitoring scores above measure decisions after averaging.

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
Saved weights under `selected` stay separate. Inside `Program`, omit `Program\`.

Saved monitoring evaluation (no training):

```powershell
python Program\evaluate_cnn_updates.py
python Program\compare_cnn_updates.py
python Program\compare_cnn_lookback.py --run
```

All three default to the selected Leaky ReLU scores; the comparison uses the original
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
