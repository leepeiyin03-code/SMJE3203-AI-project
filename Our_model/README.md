# Our own model, compared with the CNN

A second model, trained separately from the team's CNN and tested on exactly the same
left-out recordings. Nothing in `Program/` or `Results/` is changed.

```powershell
python -m pip install "numpy>=1.26,<3" scikit-learn
python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
python Our_model/train_our_model.py
```

Run the tests from inside `Our_model` with `python -m unittest test_our_model`.

## How it works

Each one-second window becomes 36 numbers: the mean, spread, RMS and range of nine current
and power signals. Four of the five candidates average these over the last five seconds
before scoring. For each left-out pair, the candidate with the best macro F1 on the other
four pairs is used. The rules were fixed before any score was seen.

## Result, 240 five-second answers

| Model | Macro F1 | Unworn found | Worn found |
| --- | ---: | ---: | ---: |
| Our model | 0.742 | 76.5% | 71.9% |
| CNN | 0.757 | 68.9% | 82.6% |

**There is no clear winner.** When the ten recordings are redrawn, the difference in macro
F1 (ours minus CNN) ranges from -0.20 to +0.16. Our model gives fewer false alarms; the CNN
misses less wear. They fail on different recordings: ours on 2 and 6, the CNN on 1.

On single one-second windows ours scores 0.706 and the CNN 0.672, but this is not a fair
comparison: ours may use up to five seconds of readings there, and the CNN one.

## Each candidate alone

| Candidate | Macro F1 |
| --- | ---: |
| ANN, 5 s average | 0.775 |
| ANN, 1 s | 0.754 |
| SVM, 5 s average | 0.699 |
| Extra trees, 5 s average | 0.690 |
| Logistic regression, 5 s average | 0.583 |

For information only. Quoting 0.775 as our result would be picking the winner after seeing
the scores.

## Limits

- Ten recordings were scored, and both models were developed on them. This is not a final test.
- Experiments 10, 17 and 18 were not opened.
- A different candidate was chosen in different rounds, so the choice itself is not stable.

## Trying to improve it

```powershell
python Program/prepare_clean_dataset.py --include-incomplete --window-samples 10 --output Dataset/cleaned_10/with_unfinished
python Our_model/improve_our_model.py
```

Three ideas were tested on one model, the ANN with a 5 s average. Macro F1 at the same 240 moments:

| Model | 5 s | 15 s | 30 s |
| --- | ---: | ---: | ---: |
| ANN as before | 0.775 | 0.821 | 0.833 |
| ANN + unfinished runs 4, 5, 7, 16 | 0.721 | 0.746 | 0.758 |
| ANN + from normal | 0.697 | 0.714 | 0.723 |
| ANN + both | 0.614 | 0.634 | 0.633 |
| CNN | 0.757 | 0.778 | 0.815 |

- **Unfinished runs made it worse.** They add only 29 windows, one of them from experiment 5.
- **Comparing with normal made it worse.** A likely reason: normal has to come from another
  recording, and recordings also differ for reasons other than wear. We did not test this.
- **Deciding over a longer time helped both models.** The warning comes later in exchange.
- "As before" was chosen in all five rounds, using only the other recordings.

Read the 0.775 with care. This ANN was picked for this test after the first comparison showed
it was the strongest candidate, so its score is probably a little high. The difference from
the CNN at 5 s ranges from -0.12 to +0.17 when the recordings are redrawn: still no clear winner.

## Our own CNN

```powershell
python Our_model/train_our_cnn.py
```

A NumPy CNN, separate from the team's: eight filters instead of four, the peak of each filter
as well as its average, and one or five seconds of readings, chosen in each round on the other
recordings. It has 241 values to learn. Macro F1 at the same 240 moments:

| Model | 5 s | 15 s | 30 s | Unworn found (5 s) | Worn found (5 s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Our CNN | 0.737 | 0.791 | 0.812 | 71.4% | 76.0% |
| Team's CNN | 0.757 | 0.778 | 0.815 | 68.9% | 82.6% |
| Our first model | 0.742 | 0.758 | 0.758 | 76.5% | 71.9% |

No clear winner: the difference at 5 s (ours minus the team's) ranges from -0.14 to +0.09
when the recordings are redrawn. The extra filters, peaks and longer view did not help.

## Combining the CNN and the ANN

`python Our_model/combine_models.py` averages the team's CNN with one fixed ANN (5 s average),
50/50. Macro F1 when the last few answers are averaged:

| Model | 5 s | 15 s | 30 s | 45 s | 60 s | 120 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.757 | 0.778 | 0.815 | 0.790 | 0.778 | 0.779 |
| ANN | 0.775 | 0.821 | 0.833 | 0.825 | 0.817 | 0.812 |
| Combined | 0.783 | 0.795 | 0.795 | 0.808 | 0.800 | 0.796 |

**Combining did not clearly help.** At 30 s, the main result, it is below both models. An earlier
look, which averaged the CNN with our first model (a different candidate each round), gave 0.841
at 30 s. That gain did not repeat with a fixed ANN, so do not quote it.

The CNN's 0.815 at 30 s is also a peak: 45 s and longer give 0.78 to 0.79.
