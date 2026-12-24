# CNC Tool Wear Detection Using a Neural Network

SMJE 3203 Artificial Intelligence mini project. The prototype classifies CNC
milling windows as **unworn** or **worn** from controller signals and demonstrates
the data-to-prediction flow in a local dashboard.

| Folder | Contents |
| --- | --- |
| `Dataset/` | Original dataset files, unchanged; generated cleaned files are local only |
| `Program/` | Cleaning, ANN training, API, tests and documentation |
| `Dashboard/` | Browser dashboard, 3D illustration, replay and frontend checks |
| `Results/` | Saved model payload, metrics and window predictions |

## Dashboard architecture

```text
Dataset CSV files
      │
      ▼
Program/prepare_clean_dataset.py
  cleaned readings → 20-reading windows → 36 sensor-statistic features
      │
      ▼
Program/train_ann.py (NumPy, local training)
      │
      ├── Results/dashboard-data.json: model weights, scaler, features, metrics
      ├── Results/metrics.json and per-experiment.json
      └── Results/predictions.csv
                   │
                   ▼
Program/serve_api.py (local Python HTTP server)
      ├── serves Dashboard/dist/ files
      ├── provides retained readings and prepared windows
      └── predicts from saved ANN weights and scaler
                   │
                   ▼
Browser dashboard: recorded CNC replay + charts + 3D view + ANN result
```

The API does not train the model. During replay, the browser requests recorded
readings and shows the machine illustration and signal charts. When a prepared
20-reading window is complete, the browser sends its window ID to `/api/predict`.
The API fetches its saved 36-feature vector, applies the scaler fitted during
training, runs the three selected ANN members, averages their probabilities and
returns the predicted condition. The 3D tool colour follows this prediction. The
recorded experiment condition is displayed separately for comparison.

The 3D view is illustrative: recorded positions are scaled for display, not used
to claim validated CNC geometry or physics. This is historical replay, not a live
machine connection. The model score is uncalibrated, and current test results
include many false worn alarms. Present it as a prototype and show its errors.

## Run the dashboard

Use PowerShell from the repository folder (the folder containing `Program`):

```powershell
python Program\serve_api.py --port 8000
```

Open <http://127.0.0.1:8000/> and keep the terminal open. Press Ctrl+C in that
terminal to stop the server. If PowerShell opens in the parent `Mini Project`
folder, enter the clone first:

```powershell
cd .\SMJE3203-AI-project
python Program\serve_api.py --port 8000
```

Choose an experiment on **System demonstration**, then press **Play**. Pause,
reset, change playback speed, or scrub the timeline. Watch the 20-reading window
fill; after it completes, the dashboard shows the ANN prediction and lets you
inspect its input features. Compare the result with the recorded condition. Use
**Model evaluation**, **How the ANN works**, **Window predictions**, and **Data and
method** for supporting explanation.

The local API uses Python's standard library. No API key, internet service, or
extra package is needed to view the dashboard. The API does not retrain the model.
For endpoint details, see [Program/API.md](Program/API.md).

## Train the ANN

Training requires NumPy. From the repository folder, install the listed dependency
if it is not already installed, then prepare the data and train:

```powershell
python -m pip install -r Program\requirements-ann.txt
python Program\prepare_clean_dataset.py
python Program\train_ann.py
```

The training script writes the updated model and result payload to `Results/`.
Restart the API after training so it loads the new payload. See
[Program/TRAINING.md](Program/TRAINING.md) for the split, model-selection rules,
commands and interpretation of the current run. Preparation tests can be run with:

```powershell
python -m unittest discover -s Program -p "test_clean_dataset.py" -v
```

## Rules for fair results

- Keep all windows from an experiment in one split.
- Select features and settings using training and validation experiments only.
- Treat the already inspected test results as evaluation evidence; do not tune on
  them and continue calling the same test set untouched.

## Dataset credit

*CNC Mill Tool Wear*, University of Michigan SMART Lab, 2018, published by Sharon
Sun: <https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>.
Licence on Kaggle: CC0 (Public Domain), checked 23 December 2026.
