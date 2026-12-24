# CNC Digital Twin dashboard

A simple report of the trained CNC worn/unworn neural network. The main interface
focuses on architecture, actual training and validation loss, model comparisons,
confusion matrices, experiment-level errors, and saved predictions. A separate
**Prediction simulation** page uses a contained 3D view to illustrate how real
recorded input windows lead to the ANN output. Performance data is never invented.

The API is our own local Python HTTP service, implemented using the standard
library. It serves existing model results. It does not call OpenAI, another AI
provider, or a remote training service. Model training runs separately in NumPy.

## Run locally

From the **SMJE3203-AI-project repository folder**:

```powershell
# After preparation and training have produced Dataset/cleaned and Results:
python Program/serve_api.py --port 8000
```

Open http://127.0.0.1:8000 in a browser. The default page is **System demonstration**.
Stop the local server with Ctrl+C. The API itself needs only standard Python;
NumPy is required only if you retrain the ANN. See [API reference](../Program/API.md).
Do not open index.html directly as a file: the browser needs HTTP to load modules
and the local model data. The dashboard itself needs no npm packages or build step.

For a static results snapshot, run `python Dashboard/prepare_dashboard.py`
and then `python -m http.server 8765 --bind 127.0.0.1 --directory Dashboard/dist`.
The static viewer checks browser inference against the saved predictions and
clearly marks snapshot mode. External hosting of static files does not host Python.

To recreate the data and train the model, see `Program/TRAINING.md`.

## Views

- **Results:** select training, validation or test data. View accuracy, balanced
  accuracy, macro F1, worn recall, the confusion matrix and explicit false-alarm
  counts. Compare the ANN with logistic regression and examine each experiment.
- **Training:** inspect the 36-to-16-to-1 architecture, optimizer settings, actual
  per-seed loss histories, selected checkpoints, candidate validation comparisons
  and the ordered input-feature list. The final prediction averages three members.
- **System demonstration:** choose an experiment and play, pause, reset, change
  speed or scrub the source timeline. Twenty progress slots show the current
  prepared window filling. At its end, inspect the actual precomputed feature
  statistics and the API's prediction from the saved ANN. The 3D pose uses recorded
  axis positions with illustrative scaling; tool colour follows the prediction.
  The recorded condition is displayed separately so false alarms remain visible.
- **Predictions:** filter and search saved window-level predictions and export
  the current result as CSV, including actual labels and worn probabilities.
- **Method:** review experiment-separated splits, the training-only scaler,
  validation-based stopping/selection and limitations of the small dataset.

## Export integrity

`dist/inference.js` implements the training-only standardization, ReLU hidden
layers, sigmoid output and mean of ensemble probabilities. On loading, the
dashboard recomputes every stored window and checks agreement with the Python
export to within 1e-7. A mismatch blocks the dashboard instead of displaying
incorrect results. No labels, experiment IDs or split indicators enter the model.
When served through the API, the dashboard reads `/api/dashboard`. Only static
hosting without that route falls back to `data.json`; an unhealthy API is not
silently replaced by older results. Additional prediction/replay endpoints remain
available for development. The simulation uses the recorded-reading and prediction
routes, with the same saved model as the results report.

Simulation clocks use the source README's nominal 100 ms sampling interval.
Removed-reading gaps retain their original spacing; no readings or feature values
are interpolated. Completed-window features come from the preparation pipeline
and are not exposed before that window ends. Resetting or seeking backwards
removes any later prediction. This is historical prediction replay, not a physics
simulation of new operating conditions or a connection to a live CNC machine.

`dist/data.json` is a reproducible snapshot, not a live training process. Rerun
`prepare_dashboard.py` after retraining to refresh it. Browser predictions are
not calibrated probabilities or safety guarantees. Results should be interpreted
at experiment level as well as window level. Changing the presentation does not
retrain the ANN or improve its measured performance. The current high false-alarm
rate is shown explicitly. The already evaluated test set must not be used for
further tuning and then described as untouched.

## Verification

```powershell
python -m unittest discover -s Program -p "test_api.py" -v
node --test Dashboard/test-*.mjs
```

