# CNC Tool Wear Detection Using a Neural Network

SMJE 3203 Artificial Intelligence mini project. Classify CNC milling windows as
**unworn** or **worn** using controller signals.

| Folder | Contents |
| --- | --- |
| `Dataset/` | Original CSV data and generated cleaned readings and feature windows |
| `Program/` | Cleaning, ANN training, validation, comparison scripts and tests |
| `Results/` | Model exports, metrics and predictions |

## Prepare and train

From the `SMJE3203-AI-project` repository folder:

```powershell
python -m pip install -r Program\requirements-ann.txt
python Program\prepare_clean_dataset.py
python Program\train_ann.py
```

Preparation creates consecutive 20-reading windows. Training compares compact
36-input networks with 8 or 16 hidden ReLU neurons, and a larger feature set.
The selected architecture averages three seeded models and applies a 0.50
worn-probability threshold. A logistic regression baseline provides comparison.

The full portable model, scaler, curves and window predictions are saved in
`Results/model-export.json`. Other outputs include `model.npz`, `metrics.json`,
`predictions.csv` and `per-experiment.json`.

## Compare and validate

```powershell
python Program\validate_ann.py
python Program\compare_ann.py
```

These commands fit temporary models on development experiments for comparison.
The five matched experiment pairs remain separate from their fold's training
experiments. The existing architecture and epoch choices used earlier validation
information, so these comparisons are exploratory. See
[training documentation](Program/TRAINING.md) and
[data preparation documentation](Program/README.md).

## Evaluation rules

Keep all windows from an experiment in the same split. Fit scaling on training
data only. Select settings on development data. The existing test results have
already been inspected; do not tune on them and claim an untouched test evaluation.
The current model has many false worn alarms and requires further validation.

## Dataset credit

*CNC Mill Tool Wear*, University of Michigan SMART Lab, 2018, published by Sharon
Sun: <https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>.
Licence on Kaggle: CC0 (Public Domain), checked 23 December 2026.
