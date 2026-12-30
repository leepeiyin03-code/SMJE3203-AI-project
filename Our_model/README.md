# Our models and tests, compared with the CNN

Everything here is tested on the same left-out recordings as the team's CNN. Nothing in
`Program/` or `Results/` is changed, and experiments 10, 17 and 18 were never opened.

## Findings in short

Scores are macro F1, for 5-second answers and for the average of the last 30 seconds.

| Finding | Evidence |
| --- | --- |
| **More recordings raise the score** | CNN 0.52 to 0.69 and ANN 0.49 to 0.71, from 2 to 8 recordings |
| **Different recordings matter more than more data** | Same amount of data: 0.54 from 4 recordings, 0.67 from 8 |
| **Never use the Z position** | The height ends in .5 (unworn) or .7 (worn) in all 11 development recordings |
| The CNN and our ANN are about equal | 5 s: 0.76 and 0.78. 30 s: 0.82 and 0.83 |
| Averaging about 30 s gives steadier answers | CNN 0.76 to 0.82, but 45 s and longer give 0.78 to 0.79 |
| Report averaged copies, never one CNN | Ten single copies scored 0.46 to 0.78 |
| Current and power are the right inputs | No other group of columns gives a clear gain |

**Tried, with no clear gain:** a bigger CNN, combining the CNN and ANN, unfinished runs 4, 5, 7
and 16, comparing with a normal recording, comparing the same point on the path, and five other
ways to train the CNN.

These recordings have now been used for many tests, so treat small differences as luck. Only the
final test on 10, 17 and 18 can confirm a result.

An early trial on a second dataset is in [`New_dataset_trial`](../New_dataset_trial/README.md).

## Our first model

```powershell
python -m pip install "numpy>=1.26,<3" scikit-learn
python Program/prepare_clean_dataset.py --window-samples 10 --output Dataset/cleaned_10
python Our_model/train_our_model.py
```

Run the tests from inside `Our_model` with `python -m unittest`.

### How it works

Each one-second window becomes 36 numbers: the mean, spread, RMS and range of nine current
and power signals. Four of the five candidates average these over the last five seconds
before scoring. For each left-out pair, the candidate with the best macro F1 on the other
four pairs is used. The rules were fixed before any score was seen.

### Result, 240 five-second answers

| Model | Macro F1 | Unworn found | Worn found |
| --- | ---: | ---: | ---: |
| Our model | 0.742 | 76.5% | 71.9% |
| CNN | 0.757 | 68.9% | 82.6% |

**There is no clear winner.** When the ten recordings are redrawn, the difference in macro
F1 (ours minus CNN) ranges from -0.20 to +0.16. Our model gives fewer false alarms; the CNN
misses less wear. They fail on different recordings: ours on 2 and 6, the CNN on 1.

On single one-second windows ours scores 0.706 and the CNN 0.672, but this is not a fair
comparison: ours may use up to five seconds of readings there, and the CNN one.

### Each candidate alone

| Candidate | Macro F1 |
| --- | ---: |
| ANN, 5 s average | 0.775 |
| ANN, 1 s | 0.754 |
| SVM, 5 s average | 0.699 |
| Extra trees, 5 s average | 0.690 |
| Logistic regression, 5 s average | 0.583 |

For information only. Quoting 0.775 as our result would be picking the winner after seeing
the scores.

### Limits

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

## Warning: the cutting height gives the answer away

In all 11 development recordings, the recorded height (`Z1_ActualPosition`) ends in .5 for the
unworn tool and .7 for the worn tool, for 94% to 98% of readings. That looks like how each tool
was set up on the machine, not a sign of wear. **Never use a Z position as a model input.** None
of our models or the team's CNN use it.

## Comparing the same point on the path

`python Our_model/path_correction.py` removes the usual pattern of the S-shaped path from every
signal. Macro F1 stayed the same: 0.771 before and 0.762 after (5 s). Position explains 61% to
70% of the X and Y current feedback, but almost none of the spindle power.

## Do the columns we leave out help?

`python Our_model/all_features.py` gives groups of columns to the same fixed ANN.

| Inputs | Count | Macro F1, 5 s | 30 s |
| --- | ---: | ---: | ---: |
| Current and power (used) | 36 | 0.775 | 0.833 |
| + speed, acceleration, tracking error | 116 | 0.715 | 0.737 |
| + Z motor current | 44 | 0.775 | 0.841 |
| + feed rate and clamp pressure | 38 | 0.758 | 0.742 |
| + voltage, program and other columns | 50 | 0.800 | 0.837 |
| Only speed, acceleration, tracking error | 80 | 0.557 | 0.629 |
| Only X and Y position | 4 | 0.474 | 0.475 |
| Only average cutting height | 2 | 0.543 | 0.644 |

Six of the 47 columns never change. No other group gives a clear gain: the largest, 0.025 at 5 s,
disappears at 30 s. The ANN misses the height shortcut only because averaging hides the decimal.

## Would more recordings raise the score?

![Macro F1 against the number of training recordings](results/more_recordings.png)

`python Our_model/more_recordings.py`, then `python Our_model/plot_more_recordings.py` (needs
Matplotlib). The same fixed ANN, 5 s answers, average of 12 random training sets:

| Training recordings | Windows | Macro F1 | Lowest to highest |
| --- | ---: | ---: | ---: |
| 2 | 160 | 0.49 | 0.32 to 0.70 |
| 4 | 327 | 0.54 | 0.40 to 0.64 |
| 6 | 493 | 0.62 | 0.53 to 0.71 |
| 8 | 638 | 0.71 | 0.67 to 0.78 |
| 8, half the windows | 319 | 0.67 | 0.56 to 0.77 |

**Yes, on this evidence.** The score rises at every step and has not levelled off. Different
recordings matter more than the amount of data: with about 320 windows, eight recordings score
0.67 and four score 0.54. The graph does not show how far it would keep rising. The training
sets overlap, more so at 8, so the small spread there is partly because the sets are alike.

## Can the team's CNN be raised?

Both tests use the team's own network with a fixed 100 training rounds. Macro F1:

`python Our_model/improve_cnn.py`

| Training recordings | 2 | 4 | 6 | 8 | all 9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 s | 0.52 | 0.56 | 0.63 | 0.69 | 0.77 |
| 30 s | 0.52 | 0.57 | 0.64 | 0.71 | 0.83 |

2 to 8 are averages over 12 random balanced sets; "all 9" is one set per round, so it is not
quite the same test. Averaging 10 copies instead of 3 changed little (0.775 and 0.770 at 5 s).
Single copies ranged from 0.46 to 0.78, so never report one copy alone.

`python Our_model/train_cnn_differently.py`

| Training method | 5 s | 30 s |
| --- | ---: | ---: |
| As now | 0.770 | 0.828 |
| Method chosen each round on the other pairs | 0.770 | 0.845 |
| Stronger regularisation (alpha 3.0) | 0.783 | 0.854 |
| Average of the last 20 rounds | 0.779 | 0.837 |
| Small noise | 0.757 | 0.828 |
| Random level shifts | 0.741 | 0.783 |
| Equal weight per recording | 0.705 | 0.718 |

**No method is clearly better.** Chosen fairly, the gain at 5 s is 0.000 (range -0.04 to +0.04).
The rows for single methods are for information; quoting the best one would be picking a winner
after seeing the scores.
