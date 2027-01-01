# Training the milling models

[Partner demo, dataset citation, results and limitations](../Milling/README.md) / [Kaggle instructions](README.md)

Run these commands from the repository root with the virtual environment active.
The saved models work without retraining. Use a fresh results directory for reproduction.
Each step writes its own timestamped runs. Keep those paths when resuming.

## 1. Prepare the nine-tool dataset

Download the [Mendeley V3 ZIP](https://doi.org/10.17632/zpxs87bjt8.3) and replace the path below.
The first command builds statistics, the second builds CNN sequences. Schema checks include
IDs, sampling clocks, finite readings and minimum sequence length.

```powershell
python Program/prepare_milling.py --all --archive "C:\path\to\milling.zip"
python Program/prepare_milling_cnn.py --all --archive "C:\path\to\milling.zip"
python Milling/verify.py
```

## 2. Rebuild the 17-input ANN

Run the contact-time comparison once per seed. The saved ensemble averages the three
estimates on each pass. Use the printed contact-time folders in seed order with
`--runs` if you have repeated any seeds.

```powershell
foreach ($seed in 7,21,42) {
    python Program/compare_milling_inspection.py --train --candidate contact_time --seed $seed
}
python Program/ensemble_milling_ann.py --run
python Program/compare_milling_accuracy.py --run
python Program/save_milling_ann.py --train
python Program/package_milling_ann.py
```

The first three runs produce the references used to verify the export. The packaging step
copies the selected model with the 115 µm advisory and validates held-out decisions.
The historical benchmark in the accuracy directory uses 120 µm as the trigger.
Use the matched replay for comparing advisory performance.

## 3. Rebuild the CNNs

```powershell
python Program/train_milling_cnn.py --train
python Program/save_milling_cnn.py --train
python Program/compare_milling_cnn_time.py --five-pass --train
```

The single-pass training script needs the ANN accuracy report to align pass IDs and
compare held-out predictions. Only the training tools supply fit targets. The export
script verifies the single-pass folds and fits a separate demo ensemble. The final
command trains 27 five-pass networks and can take hours on CPU. To continue an
interrupted five-pass run, use `--five-pass --resume <printed-folder>` in place of
`--five-pass --train`. Keep the settings, data and training code identical.

The five-pass checkpoints retain the original filter and dense weights per seed.
The published held-tool NPZ files group three seeds with their shared scaling parameters.
The comparison uses earlier passes of the same held-out tool as sensor history and scores
only the current pass. The scalar wear labels never enter the prediction inputs.

## 4. Check the demo

```powershell
python Program/test_milling_cnn.py
python Milling/demo.py
python Program/check_milling_advisories.py
```

The last command uses the bundled historical CSV. Supply both `--ann` and `--cnn`
to compare a new ANN advisory export directory and a five-pass prediction directory.
The latch trial assumes the alert stays active until tool change. The demo continues
to use the 30-second cutting-time hold. A positive delay is late. A negative delay is early.
