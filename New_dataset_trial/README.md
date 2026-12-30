# Early trial on a second milling dataset

A trial only. It does not change the team's model, data or results.

Dataset: Piecuch and Zabinski, *CNC Milling Process Dataset*, 2025,
<https://doi.org/10.6084/m9.figshare.28589216>, CC BY 4.0
([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12006439/)). It has 968 milling cycles from
14 tools, each used from new until it broke. The data is not stored in this repository.

## Results on 929 cycles from 13 left-out tools

| Model | Macro F1 | Unworn found | Worn found |
| --- | ---: | ---: | ---: |
| ANN, current signals, compared with normal | 0.835 | 92% | 74% |
| CNN, raw current, compared with normal | 0.765 | 85% | 68% |
| ANN, current signals, raw values | 0.758 | 87% | 63% |
| No sensors: replace after a fixed number of cycles | 0.674 | 84% | 50% |

"Normal" is the average of each tool's own first three cycles, which are not scored.

## Read with care

- "Worn" means the last 30% of a tool's life. That was our choice; the data gives cycles left.
- **Do not compare these scores with our current dataset.** The machine, material and meaning
  of worn are different.
- Both models miss most of the wear on tools 101 and 102.
- Only one CNN design was tried, with no tuning.

## Run it

```powershell
python -m pip install "numpy>=1.26,<3" scikit-learn
```

Save `FeatureAndMetadata_Milling.csv` (1.8 MB) from the dataset page in `New_dataset_trial/data/`.

```powershell
python New_dataset_trial/try_new_dataset.py
python New_dataset_trial/get_current.py
python New_dataset_trial/try_cnn.py
```

`get_current.py` downloads about 2.5 GB, not the full 25 GB. The CNN then takes about 30 minutes.
