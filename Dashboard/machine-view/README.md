# Live demo and model sheet

Two pages that need no server. Double-click either file to open it.

- **`machine_twin.html`**: the live demo. Recorded readings stream in, our 3D mill moves with
  the recorded positions, and the trained ANN runs inside the page. It answers after every
  20 readings and shows whether the answer is right.
- **`dashboard.html`**: the model sheet. Scores, confusion matrix, baseline, training loss,
  signal importance, versions compared, every prediction and the limitations.

## Giving the demo

1. Press **Start live demo**. It plays the three test experiments in turn: 18, 17, then 10.
2. In experiment 18 the tool is worn and the model is nearly always right.
3. In experiment 17 the tool is unworn, but the model keeps saying worn. Show this too: false
   alarms are the model's main weakness.
4. **Show the 36 inputs** opens exactly what the network received for the last window.
5. **Open a CSV** cleans and scores a raw experiment file from `Dataset/`. It uses the same
   rules as `prepare_clean_dataset.py`.

This replays recorded data. It is not connected to a machine, and the movement is scaled for
display. The mill is a simplified model made with `blender/build_mill.py`.

## Rebuild after retraining

Needs NumPy. Edit the pages in `src/`, not the built files.

```powershell
python Program/prepare_clean_dataset.py
python Dashboard/machine-view/build_pages.py
```

The build stops if the saved predictions do not match the saved model. Three.js is included
under its MIT licence.
