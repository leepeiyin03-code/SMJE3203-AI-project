# Machine view and model sheet

Two extra pages that show the same saved ANN results as the main dashboard:

- **`machine_twin.html`**: a 3D mill that replays one experiment. Pick an experiment, press
  Play, and compare the model's answer with the actual tool condition.
- **`dashboard.html`**: a one-page model sheet with test scores, confusion matrix, baseline,
  training loss, signal importance and every prediction for the held-out experiments.

Double-click either file to open it. No server is needed. An internet connection only
improves the fonts.

All numbers come from `Results/dashboard-data.json`. After retraining, rebuild both pages
(needs NumPy):

```powershell
python Dashboard/machine-view/build_pages.py
```

Edit the pages in `src/`, not the built files. This is a replay of recorded data, not a live
machine. The mill is a simplified illustration made with `blender/build_mill.py`. Three.js is
included under its MIT licence.
