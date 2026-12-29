# Live demo and model sheet

Two pages that need no server. Double-click either file to open it.

- **`machine_twin.html`**: the live demo. Recorded readings stream in, our 3D mill moves with
  the recorded positions, and the saved CNN runs inside the page. It answers every 5 seconds
  and shows whether the answer is right.
- **`dashboard.html`**: the model sheet. Scores, confusion matrix, comparison with our ANNs,
  every recording and prediction, how the network works, and the limits.

## What the live demo shows

- **Worn probability**: how strongly the model leans towards worn. It is not an amount of wear.
- **Normal range**: the middle 90% of one-second average spindle power in other unworn
  recordings at the same feed rate. Experiment 2 has none, because it is the only unworn
  recording at its feed rate. This is context for the viewer; the CNN makes the decision.
- **Distance from normal**: spindle power now, compared with the normal average.

Each recording is scored by the saved model that never trained on it. A new file is scored by
the average of all five models, and that accuracy has not been measured. The page recognises
experiments 9, 10, 17 and 18 and does not score them: 9 was used to train every model, and
the others are kept for the final test.

## Giving the demo

1. Press **Start live demo**. It plays experiments 14, 3 and 1 at 10× speed, about one minute.
2. Experiment 14 has a worn tool: 38 of 39 answers are right.
3. Experiment 3 has an unworn tool: all 24 answers are right.
4. Experiment 1 has an unworn tool, but only 5 of 21 answers are right. Show this too: false
   alarms are the model's main weakness.
5. **Show the 90 inputs** opens exactly what the network received for the last window.
6. **Open a CSV** cleans and scores a raw experiment file, with the same rules as
   `prepare_clean_dataset.py`. Experiment 4 is a good one to try.

This replays recorded data. It is not connected to a machine, and the movement is scaled for
display. The mill is a simplified model made with `blender/build_mill.py`.

## Rebuild after the results change

Needs NumPy. Edit the pages in `src/`, not the built files. Nothing is trained.

```powershell
python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
python Dashboard/machine-view/build_pages.py
```

The pages read `Results/original_cnn/reference` and the ANN scores in
`Results/experiment_history.json`. The build stops if any score differs from the saved
results. To show a new grouped run, copy it into the reference folder with its five-second
results first. Three.js is included under its MIT licence.
