# Local CNC prediction and replay API

The API serves the dashboard, saved ANN model results, and historical CNC readings
from one local address. It is a **historical-data replay prototype**. It has no live
machine connection, no machine-control commands and no model-training route.

## Start

From the **SMJE3203-AI-project repository folder**:

```powershell
python Program/serve_api.py --port 8000
```

Open **http://127.0.0.1:8000/**. Use Ctrl+C to stop the server. The API and portable
ANN inference use only Python's standard library, so they do not require NumPy,
FastAPI, an OpenAI key, or a package download. The preparation and training outputs
must already exist:

- `Results/dashboard-data.json`
- `Dataset/cleaned/cleaned_readings.csv`
- The dashboard assets in `Dashboard/dist/`

After changing these outputs, restart the API to load the new snapshot. It does
not retrain the model or rewrite any dataset. A different local port can be chosen
with `--port`; the host remains `127.0.0.1`.

## Routes

| Method and route | Result |
| --- | --- |
| `GET /api/health` | API version, replay mode, experiment/window counts |
| `GET /api/dashboard` | Dashboard model, metrics, curves and saved window inputs |
| `GET /api/model` | Exact ordered input feature names, threshold and selected-model information |
| `GET /api/experiments` | Fourteen cleaned experiment summaries |
| `GET /api/experiments/17/readings?offset=0&limit=500` | A page of source-indexed position and spindle readings |
| `GET /api/windows?experiment_id=17&split=test` | Prepared feature windows, optionally filtered by experiment and split |
| `POST /api/predict` | Prediction from one saved window or a complete named feature vector |

Reading pagination uses a **row offset in the cleaned experiment**, not an original
sample number. `limit` is 1–1000 and defaults to 500. Use `next_offset` until it is
`null`. A past-the-end offset returns an empty list. The `windows` endpoint has at
most the saved 505 windows and does not paginate.

Each reading has this shape:

```json
{
  "sample_index": 34,
  "time_seconds": 3.4,
  "stage": "Layer 1 Up",
  "position": {"x": 150.0, "y": 73.0, "z": 29.5},
  "spindle_velocity": 45.9,
  "spindle_current": 59.0,
  "spindle_power": 0.441,
  "feedrate": 6.0,
  "clamp_pressure": 4.0
}
```

`sample_index` remains the zero-based data row in the original experiment CSV.
`time_seconds` is estimated as `sample_index * 0.1` from the source README's
sampling interval; it is not a measured timestamp. Gaps in source indices remain
gaps in the API. A replay should mark these gaps, not fabricate missing readings.
Positions and spindle readings retain the source values and units. Scaling the
3D illustration does not validate physical machine geometry or kinematics.

## Request predictions

The quickest test uses an existing window ID. Obtain a valid ID from `/api/windows`:

```powershell
$windows = Invoke-RestMethod 'http://127.0.0.1:8000/api/windows?experiment_id=17'
$body = @{window_id = $windows.windows[0].id} | ConvertTo-Json
Invoke-RestMethod 'http://127.0.0.1:8000/api/predict' -Method Post -ContentType 'application/json' -Body $body
```

To predict a separately prepared window, send `{"features": {"feature_name": value,
...}}`. Include **exactly** the feature names from `/api/model`, with finite numeric
values. Inputs are the original, unstandardized window statistics. The API applies
the saved training scaler itself. A complete example using a saved window:

```powershell
$model = Invoke-RestMethod 'http://127.0.0.1:8000/api/model'
$window = $windows.windows[0]
$features = @{}
for ($i = 0; $i -lt $model.feature_names.Count; $i++) {
    $features[$model.feature_names[$i]] = $window.features[$i]
}
$body = @{features = $features} | ConvertTo-Json -Depth 5
Invoke-RestMethod 'http://127.0.0.1:8000/api/predict' -Method Post -ContentType 'application/json' -Body $body
```

Send either `window_id` or `features`, not both. Extra inputs, missing features,
labels, experiment IDs, strings, booleans, NaN and infinity are rejected. Do not
send a single raw controller reading: the trained model expects statistics of a
complete 20-reading cutting window. Prediction responses include:

```json
{
  "probability_worn": 0.8,
  "predicted_label": 1,
  "predicted_condition": "worn",
  "threshold": 0.5,
  "model_name": "Compact ANN · 16 neurons",
  "source": "provided-features"
}
```

The number above is an example of the response shape. Actual predictions are
computed from the supplied values. Probabilities are uncalibrated model outputs,
not percentages of physical wear or remaining tool life.

## Errors and boundaries

Errors are JSON: `{"error":{"code":"...","message":"..."}}`. Invalid inputs
return 400; unknown routes/windows/cleaned experiments return 404; unsupported
content types return 415; request bodies over 256 KiB return 413. Requests must use
`Content-Type: application/json` and a normal `Content-Length`; chunked bodies are
not supported.

The server binds only to loopback and rejects foreign Host/Origin headers. It does
not enable wildcard CORS or accept another website as an API client. The static
file handler is restricted to `Dashboard/dist`, with directory listings and path
traversal disabled. This is a local research server, not an authenticated public
deployment. A future live-machine or internet-facing API needs its own access,
transport and data-source design.

At startup, every saved model probability is checked against pure-Python inference
with a tolerance of 1e-10. API inference uses the exported mean/scale, ReLU hidden
layer, sigmoid output and average of three trained members. It does not read the
recorded label to decide the prediction. The known weak test performance and
false-alarm rate remain unchanged; adding an API does not improve the ANN.

## Verify

```powershell
python -m unittest discover -s Program -p "test_api.py" -v
```

The tests start an ephemeral loopback server, check real-source telemetry and gap
preservation, verify all 505 saved probabilities, exercise prediction validation,
and check route, origin and static-file boundaries. No browser automation is used.
