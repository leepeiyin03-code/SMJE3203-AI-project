# Milling tool wear | ANN and CNN

**Start with [demo.py](demo.py)** to run the ANN and CNN locally. For dashboard playback
use [passes.csv](evaluation/passes.csv). It contains held-out estimates for every recorded pass,
so playback works without a machine, the source ZIP or a training run.

This project estimates **current flank wear (VB) in micrometres** after a completed cutting pass.
The [Kaggle CNC project](../README.md#kaggle-cnc-classifier) predicts a binary tool condition
from another machine and uses a different clock. Its inputs, scores and weights belong to that project.

## Run the demo

From the repository root in PowerShell with Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\Milling\requirements.txt
.\.venv\Scripts\python.exe .\Milling\demo.py
```

The example contains five prepared passes from Tool 1. The script prints estimates from both
all-tool demo models, then independently checks all three held-out ensembles against the CSV.
The last line should start with `Verified ANN`. Keep `Program` and `Milling` together when cloning.

## What to give the dashboard

| Model | Saved files | Input after each pass |
| --- | --- | --- |
| ANN17 | [Demo weights](models/ann17/all_tools.npz) / [monitor](../Program/milling_ann_monitor.py) | 16 sensor statistics plus cumulative cutting seconds |
| Single-pass CNN | [Demo weights](models/cnn/all_tools.npz) / [monitor](../Program/replay_milling_cnn.py) | Two sequences of 20 ms frames plus cumulative cutting seconds |
| Five-pass CNN | [Held-out ensembles](models/five_pass/) / [example](demo.py) | Current and four prior passes from one tool, plus current cumulative cutting seconds |

The two `all_tools.npz` files are separate fits on all nine tools. Load them from their own model directories.
Use the `held_tool_N.npz` files for historical evaluation of tool N. Each contains scalers and three
networks (seeds 7, 21 and 42). Average their wear estimates before applying the advisory.
The five-pass directory contains nine evaluation ensembles. It has no all-tool demo fit.

### Replay contract

Group by `machine, tool`, sort by numeric `run`, and process one row per completed pass.
Use `ann_um`, `cnn_um` or `five_pass_um` for the chosen series. Use `contact_s` for cumulative
cutting seconds and `wear_um` for the recorded reference overlay. Predictions in the CSV already
exclude the tool being replayed. Never feed the recorded wear, filenames or IDs into the networks.

1. At an estimate **>=115 µm**, switch on **Inspection advisory** and remember the current cutting time.
2. Each qualifying estimate refreshes the hold. Stay active while fewer than **30 cutting seconds**
   have passed since the latest qualifying estimate. Reset for every tool installation. Time spent idle
   does not advance the cutting clock. The scripts update at pass ends.
3. Compare the recorded label with **120 µm** to score the warning. Show wear, advisory state and
   recorded reference separately. An expired advisory does not establish that the tool is safe.

The ANN and single-pass CNN monitors return a new-alert flag for an inactive-to-active transition.
Keep one monitor per machine, use an installation ID that changes on replacement and supply
strictly increasing cumulative cutting seconds. A replay started midway needs the earlier passes
for the hold state. The 110 µm notice and latched warning were offline experiments only.

### Inputs and architecture

- **ANN17** takes mean, standard deviation, RMS and range for X/Y/Z cutting force and spindle torque.
  The last input is cumulative tool contact time in seconds. Use the exported `inputs` order.
  Each network has 17 inputs, eight ReLU neurons and one linear output.
- **CNN** uses separate force and torque clocks. For each full 20 ms frame compute mean and RMS
  per channel in that order. X/Y/Z forces at 25 kHz produce six columns (500 samples/frame).
  Spindle torque at 500 Hz produces two columns (10 samples/frame). Drop incomplete tails independently.
  Four filters per branch span three frames. ReLU and mean pooling give eight sensor features per pass.
  Cutting time and these features go through eight hidden ReLU neurons and one linear output.
- **Five-pass CNN** shares those filters and combines the ordered pass summaries with cutting time
  (41 values). At startup repeat the first available pass. Reset history on a new tool or missing run.
  Keep chronological order. No convolution crosses a pass boundary. The held-out weights use the original
  unweighted loss. The 1.5x trial increased misses from 58 to 63 and early passes from 217 to 232.

## Matched development results

All rows use the same **115 µm advisory, 120 µm reference and 30-second hold**.
Leave one whole tool out, train on eight and repeat nine times. Scale sensor inputs,
contact time and targets using each training fold. The frozen comparison covers 6,418 passes,
875 at or above 120 µm. MAE weights each tool equally. Accuracy, recall and high-wear F1 count passes.

| Model | MAE (µm) | Accuracy | High-wear recall | High-wear F1 | Misses | Early passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ANN17 | 4.86 | 95.93% | 92.34% | 86.09% | 67 | 194 |
| Single-pass CNN | 5.07 | 96.28% | 90.74% | 86.92% | 81 | 158 |
| Five-pass CNN | 4.64 | 95.72% | 93.37% | 85.60% | 58 | 217 |

Use the ANN for a simple per-pass integration. The five-pass CNN caught more high-wear passes.
The single-pass CNN gave fewer early-warning passes. A pass with an active advisory below 120 µm
counts against precision even if it provides useful advance notice. One alert may span many passes.
Older training summaries used a 120 µm trigger, which changes warning metrics but leaves wear estimates intact.

### Limits to explain in the demo

- Tool 1 crossed the recorded inspection reference 35 passes before the ANN warned and 33 before
  the five-pass CNN warned. On Tool 7 the five-pass warning came 73 passes early. Check timing per tool.
- The ANN's hold expired on Tool 5 during high wear. A replay holding until replacement recovered
  11 misses. It assumed no manual reset. Operators still need a documented inspection process.
- The nine tools share a controlled experimental setup. The same tools informed design choices.
  Scores are development estimates, with correlated passes and no fresh factory validation.
  Test new machines, tools, materials, sensor calibration and cutting conditions before deployment.
- The study used about **150 µm** as its end-of-life point. Our **120 µm** inspection reference
  and **115 µm** advisory are project choices. Some wear values are interpolated from cutting time,
  which the models also use. Confirm timing with direct inspections and part tolerances.
- These models estimate wear after a pass. They cannot certify part quality, guarantee a safe stop,
  predict sudden breakage or tell how many passes remain. Keep operators responsible for inspection.

## Dataset and reproduction

Tobias Stiehl (2023), [Multivariate time series data of milling processes with varying tool wear and machine tools, Mendeley Data V3](https://data.mendeley.com/datasets/zpxs87bjt8/3)
([DOI](https://doi.org/10.17632/zpxs87bjt8.3), [dataset paper](https://doi.org/10.1016/j.dib.2023.109574)).
Nine cutters, three machines, 6,418 passes. The example contains derived sensor frames and
statistics. The replay combines the original pass IDs, wear and time labels with project estimates.
These dataset derivatives are attributed to the source under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The dataset is separate from the [Kaggle worn/unworn dataset](https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill).
Download the original V3 milling ZIP only for full verification or training. Keep the ZIP outside Git.
For full preparation from the repository root, set `$archive` to its local path.

```powershell
.\.venv\Scripts\Activate.ps1
$archive = "C:\path\to\milling.zip"
python Program/prepare_milling.py --all --archive "$archive"
python Program/prepare_milling_cnn.py --all --archive "$archive"
python Milling/verify.py
```

Preparation checks the source index and labels, validates the signals and prepares whole-pass
features and independent frame sequences. Generated data lives under `Dataset/milling_prepared`.
Verification reloads all 27 held-out ensembles and checks estimates against the replay within
0.000001 µm. To compare warning policies from the bundled CSV alone, run
`python Program/check_milling_advisories.py`. See [training steps](../Program/MILLING.md) for manual retraining.
