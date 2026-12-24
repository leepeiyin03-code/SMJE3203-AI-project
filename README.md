# CNC Tool Wear Detection Using a Neural Network

SMJE 3203 Artificial Intelligence mini project. The goal is to classify a CNC
milling tool as **unworn** or **worn** from the machine's own controller signals.

| Folder | Contents |
| --- | --- |
| `Dataset/` | Original dataset files, unchanged |
| `Program/` | Data preparation scripts, tests and [full documentation](Program/README.md) |

## Quick start

Python 3.10 or newer. Data preparation needs no extra packages. Run from this folder:

```powershell
python Program/prepare_clean_dataset.py
python -m unittest discover -s Program -p "test_clean_dataset.py" -v
```

The first command writes the cleaned readings and window features to
`Dataset/cleaned/`. That folder is generated, so it is not stored in Git.

## Rules for fair results

- Split by experiment, never by row or window.
- Choose features and settings on the training and validation experiments only.
- Use the test experiments (10, 17 and 18) once, at the end.

## Dataset credit

*CNC Mill Tool Wear*, University of Michigan SMART Lab, 2018, published by Sharon Sun:
<https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>.
Licence on Kaggle: CC0 (Public Domain), checked 23 December 2026.

## ANN training and results dashboard

The training workflow is documented in [Program/TRAINING.md](Program/TRAINING.md).
It compares small neural networks with a logistic-regression baseline using
experiment-separated training, validation and test sets. Results and a portable
model export are saved in `Results/`.

The [ANN results dashboard](Dashboard/README.md) presents the trained architecture,
training and validation loss, candidate comparisons, confusion matrices,
baseline results and errors by experiment. Its main interface focuses on the ANN.
A separate **Prediction simulation** tab connects recorded input windows to model
outputs, with a 3D illustration, feature inspection and actual-label comparison.
After preparation and training:

```powershell
python Program/serve_api.py --port 8000
```

Open http://127.0.0.1:8000. The local Python API serves the saved ANN results, with
no additional packages or API keys. It is not an external AI service and does not
perform model training. See [Program/API.md](Program/API.md) for endpoint contracts
and examples, and [Program/TRAINING.md](Program/TRAINING.md) to reproduce training.
