# CNC Digital Twin dashboard

This is a system demonstration of the CNC tool-wear monitoring concept. Its main
view connects historical CNC data, signal trends, an illustrative 3D machine, and
a trained ANN worn/unworn estimate. Other pages provide model-evaluation and
training evidence. No performance data is invented.

## Start it

From the repository folder (`SMJE3203-AI-project`):

```powershell
python Program\serve_api.py --port 8000
```

Open <http://127.0.0.1:8000/>. Leave the PowerShell window running while showing
the dashboard; press Ctrl+C there to stop the API. If you started in the parent
`Mini Project` directory, first run `cd .\SMJE3203-AI-project`.

The API and dashboard use only Python's standard library and browser features.
NumPy is needed only to train the model. Open `index.html` through this local
server; opening it as a file prevents browser modules and API calls from working.

## Present the system

1. On **System demonstration**, choose a recorded experiment.
2. Press **Play**. The 3D illustration and spindle signal charts follow retained
   readings from that experiment. Controls let you pause, reset, change speed and
   scrub through the recording.
3. The 20-reading progress display shows a prepared input window filling. At the
   end of a complete window, inspect its 36 prepared feature values and the ANN
   output. The dashboard does not reveal that window's prediction early.
4. Compare **Predicted condition** with **Recorded experiment condition**. This
   makes false alarms and missed worn windows visible as well as correct results.
5. Use **Model evaluation** and **How the ANN works** for metrics, errors, training
   curves, candidate comparison and architecture. **Window predictions** supports
   searching and CSV export; **Data and method** explains splits and limitations.

The tool colour represents the ANN prediction. It is not a sensor that measures
physical wear. The displayed probability is uncalibrated. The model's test results
have many false worn alarms, so the demonstration is a research prototype, not a
validated alarm or remaining-tool-life estimate.

## Architecture and data flow

```text
Dataset/ experiment CSVs
       │
       ▼
Program/prepare_clean_dataset.py
       ├── cleaned readings (removed readings and source gaps retained in audit)
       └── 20-reading windows with 36 compact sensor-statistic features
                         │
                         ▼
Program/train_ann.py (NumPy, run separately)
       ├── training-only feature scaler
       ├── selected 36 → 16 ReLU → 1 sigmoid, three-seed ANN ensemble
       └── Results/dashboard-data.json (weights, scaler, features, predictions)
                         │
                         ▼
Program/serve_api.py (Python standard library, local only)
       ├── GET /api/dashboard: saved dashboard results and model export
       ├── GET /api/experiments/.../readings: historical replay data
       ├── GET /api/windows: prepared windows and feature vectors
       └── POST /api/predict: apply saved scaler + ensemble to a completed window
                         │
                         ▼
Dashboard/dist/ browser interface
       ├── recorded signal charts and source-clock playback
       ├── 3D machine illustration driven by recorded positions
       └── prediction result drives tool colour; recorded label stays separate
```

The API loads `Results/dashboard-data.json` at startup and does not train or alter
the data. For each completed window in the replay, the browser posts the saved
window ID. The API looks up the prepared feature vector, standardizes it using the
saved training scaler, evaluates the ANN ensemble and returns the average worn
probability and thresholded class. Model and browser exports are checked against
all 505 saved windows when training results are generated/loaded.

## Retrain and refresh

From the repository folder, with NumPy installed:

```powershell
python Program\prepare_clean_dataset.py
python Program\train_ann.py
python Program\serve_api.py --port 8000
```

If the server is already running, stop it with Ctrl+C and start it again after
training. Training is not triggered from the dashboard. See
[Program/TRAINING.md](../Program/TRAINING.md) and [Program/API.md](../Program/API.md).

## Historical replay limits

The simulation replays recorded runs; it does not create new machining physics,
connect to a live CNC, or send machine-control commands. Source time uses the
README's nominal 100 ms interval. Removed-reading gaps remain visible; no missing
readings or features are interpolated. Recorded positions are normalized for the
illustration and do not define validated machine dimensions or kinematics.

## Verification

```powershell
python -m unittest discover -s Program -p "test_api.py" -v
node --test Dashboard/test-*.mjs
```
