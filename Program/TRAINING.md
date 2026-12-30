# Current best monitoring candidate: Leaky ReLU CNN

See [project README](../README.md) for exact architecture, performance and caveats.

The retained recipe is 10 readings x 9 sensor channels, four filters, kernel three,
Leaky ReLU slope 0.01, temporal mean pooling, sigmoid; Adam 0.003, alpha 0.1,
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

These do not train models. Their defaults use `Results/leaky_relu_cnn/reference`.
To evaluate a fresh run, give its exact folder to `evaluate_cnn_updates.py --results`.
Give that evaluator output folder to `compare_cnn_updates.py --candidate`.

Selected monitoring macro F1: 0.774; 35 false alarms, 19 missed Worn updates;
coverage 240/262 (91.6%). ReLU reference: F1 0.757, 37 false alarms, 21 misses.
Experiment 13 remains unchanged at 17/33 misses. Repeated development selection
makes these exploratory results, not an independent final test.

`compare_cnn.py --run` retains the original ReLU baseline procedure.
`train_temporal_cnn.py --train` performs single-split early-stopped training and
now defaults to the selected activation, but is a different evaluation protocol.
Discarded tuning recipes/results remain summarized in `Results/experiment_history.json`.
