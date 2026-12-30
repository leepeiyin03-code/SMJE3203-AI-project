# Current best monitoring candidate: Leaky ReLU CNN

See [project README](../README.md) for exact architecture, performance and caveats.

The retained recipe is 10 readings x 9 sensor channels, four filters, kernel three,
Leaky ReLU slope 0.01, temporal mean pooling, sigmoid; Adam 0.003, alpha 3.0,
batch 64, seeds 7/21/42, threshold 0.50 and equal class weights.

From `Program`, launch training manually:

```powershell
python train_leaky_cnn.py --run
```

Nested paired development evaluation uses inner folds to select epochs from
40/100/200/300. Scalers fit training samples only. The five outer-fold ensembles
are not a single final deployment model. Generated runs save separately under
`Results/leaky_relu_cnn/grouped_runs/<timestamp>`.

To evaluate the preserved selected scores and compare them against original ReLU:

```powershell
python evaluate_cnn_updates.py
python compare_cnn_updates.py
```

These do not train models. Their defaults use `Results/leaky_relu_cnn/selected`.
To evaluate a fresh run, give its exact folder to `evaluate_cnn_updates.py --results`.
Give that evaluator output folder to `compare_cnn_updates.py --candidate`.

At five seconds, alpha 3.0 has macro F1 0.7742, 33 false alarms and 21 misses.
The trailing 30-second mean gives macro F1 0.8365, 28 false alarms and 11 misses.
Both cover 240/262 active updates. Experiment 13 accounts for nine of the 11 misses.

`compare_cnn.py --run` retains the original ReLU baseline procedure.
`train_temporal_cnn.py --train` performs single-split early-stopped training and
now defaults to the selected activation, but is a different evaluation protocol.
Discarded tuning recipes/results remain summarized in `Results/experiment_history.json`.

## Fixed monitoring-history comparison

From `Program`, run `python compare_cnn_lookback.py --run` to compare the preserved
Leaky ReLU five-second updates with an equal-weight average of available past
updates in `(tick-30,tick]`. This processes saved scores only. Updates still occur
every five seconds, and currently unavailable ticks remain abstentions. It does
not average raw windows directly, interpolate gaps, or fit/change model weights.
Histories can span stages and gaps; the number of contributing updates is recorded.
Early/gapped histories may contain fewer than six scores. The longer rule may
delay detection of changes, which fixed-condition runs cannot validate. Treat
improvements as developmental and preserve both saved runs.

## Alpha selection

See `Results/leaky_relu_cnn/alpha_summary.csv` for all six fixed settings.
The grouped trainer uses alpha 3.0. To reproduce the earlier reference, set
`RECIPE['alpha']` to 0.1 in `train_leaky_cnn.py`. The fixed-alpha comparison
uses repeatedly inspected development folds. The separate inner-selection
results are saved in `Results/leaky_relu_cnn/inner_selection.json`.
