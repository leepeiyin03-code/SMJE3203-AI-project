# CNC tool wear detection ? original temporal CNN

This project now focuses on the original, unweighted nine-signal CNN. Discarded ANN, context, weighted-model and blend experiments have been removed. A compact history remains in `Results/experiment_history.json`.

## Project layout

- `Dataset/`: original 18 experiment recordings, source metadata and existing generated datasets.
- `Program/prepare_clean_dataset.py`: existing quality filters and same-stage window preparation.
- `Program/cnn_core.py`: training-only scaler, Adam, sigmoid and CSV helpers.
- `Program/train_temporal_cnn.py`: original CNN and optional single-validation-split training.
- `Program/compare_cnn.py`: original CNN grouped development training with inner-fold epoch selection.
- `Program/evaluate_cnn_updates.py`: saved grouped scores to five-second monitoring updates; no training.
- `Dashboard/machine-view/`: live demo and model sheet for the saved CNN. Open `machine_twin.html`; no server needed.
- `Results/original_cnn/reference/`: preserved original grouped models, scalers, predictions and monitoring results.

## Current architecture

One window contains **10 consecutive readings ? 9 signals** (one nominal second at 0.1 seconds per reading).

```text
10 ? 9 -> valid Conv1D (4 filters, kernel 3) -> ReLU
       -> mean across 8 time positions -> 4 pooled values
       -> sigmoid -> one Worn score
```

The nine signals are `CurrentFeedback`, `OutputPower`, and `OutputCurrent` from the spindle (`S1`), X axis (`X1`), and Y axis (`Y1`). Stage names, feed rate, clamp pressure, IDs and labels are not model inputs. Stage is used in preparation to prevent windows crossing operations. Standardization uses training samples only. Three seeded models (7, 21, 42) are averaged; Worn means score >= 0.50.

The original recipe is Adam learning rate 0.003, batch size 64, alpha 0.1, four filters and kernel size three, with **no class weighting**.

## Run manually

From the repository folder:

```powershell
python -m pip install -r Program\requirements-cnn.txt
# Only rebuild if needed; existing generated data is preserved locally.
python Program\prepare_clean_dataset.py --window-samples 10 --output Dataset\cleaned_10
# Fits models: launch manually when ready.
python Program\compare_cnn.py --run
```

For ordinary training on the original train/validation split instead of grouped development evaluation:

```powershell
python Program\train_temporal_cnn.py --train
```

This defaults to `cleaned_10` and all nine signals. It uses validation-loss early stopping (max 300 epochs, patience 30, min_delta 0.0001), with unweighted classification loss. It saves new timestamped models under `Results/original_cnn/validation_runs`. Its validation metrics differ from grouped and monitoring metrics.

To summarize saved grouped predictions without training:

```powershell
python Program\evaluate_cnn_updates.py --results Results\original_cnn\reference
```

Inside `Program`, omit the `Program\` prefix and use `..\Results\original_cnn\reference` for the results argument. Fresh grouped runs save under `Results/original_cnn/grouped_runs`; pass their exact timestamp folder to the monitoring script.

## Preserved original results

The grouped models are copied unchanged from the original one-second run `20261229T123311471016Z`. All **849 preserved window scores** were verified against the retained model parameters and scalers with **zero numerical difference** during cleanup; no training was performed.

| Evaluation | Count | Accuracy | Balanced accuracy | Macro F1 | Unworn recall | Worn recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grouped development windows | 849 | 67.4% | 67.4% | 0.672 | 60.3% | 74.6% |
| Five-second mean monitoring updates | 240 | 75.8% | 75.8% | 0.757 | 68.9% | 82.6% |

Monitoring uses only completed-window scores from `(tick-5, tick]`, with no future samples, stale carry-forward or interpolation. The original saved monitoring confusion matrix is `[[82, 37], [21, 100]]`: 37 false wear alarms and 21 missed Worn updates. Of 262 active intervals, 240 have scores (91.6% coverage); 22 abstain. These metrics exclude inactive intervals and beyond-recording boundary ticks. They do not describe the same observations as the window-level metrics.

## Evaluation boundaries

Original split: training 1/2/3/6/8/12/14/15, validation 9/11/13, test 10/17/18. Every experiment remains in one split. One-second preparation yields 597 training, 286 validation and 285 test windows. Existing generated data is ignored by Git; reproduce it using the preparation command after cloning.

Grouped development evaluation leaves out pairs (1,6), (2,8), (3,15), (11,13), (12,14). Experiment 9 contributes training windows but receives no outer score. For each outer pair, inner folds choose epochs from 40/100/200/300 by macro F1, balanced accuracy, then fewer epochs. Each fold fits its own channel scaler. No outer-pair validation-loss early stopping is used. The five saved model sets are **fold models, not one model trained on all development runs**.

These experiments have been examined repeatedly. Their scores are exploratory development evidence, not an untouched final test. The retained CNN training/evaluation scripts do not load test feature tables or test recordings. More windows do not create more independent experiments.

## Data source

*CNC Mill Tool Wear*, University of Michigan SMART Lab, published by Sharon Sun: <https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>. Original dataset notes remain in `Dataset/README.txt`.
