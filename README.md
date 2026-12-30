# DuoBeat

**Heart rate from the wrist, with a confidence you can trust.**

DuoBeat is a compact neural network that estimates heart rate (HR) from the photoplethysmogram (PPG) and the acceleration of the wrist. Smartwatches often show a wrong HR while the wearer moves, and they rarely say so. DuoBeat gives every value a confidence, so uncertain values can be left out.

- **Accurate when it speaks.** Values with a confidence of at least 0.8 are off by 1.4 BPM in daily life (PPG-DaLiA) and by 0.9 BPM on a Galaxy Watch, for people the network had never seen.
- **Honest about doubt.** On the three larger test sets, the stated and the observed probability of being right differ by less than one percentage point on average.
- **Compact.** 1.78 million parameters. A new value every 2 s takes 4 ms on one server core.
- **Live.** Each value uses only samples recorded before it is shown.

This repository holds the code, all trained networks, the predictions behind every number below, and the scripts to train and test everything again.

![Heart rate over a whole session and on a treadmill](assets/session.png)

*HR of two people the network had never seen: ECG (black), DuoBeat where its confidence is at least 0.8 (blue), and the HR computed by the device itself (green, shifted by its average delay). Resting is shaded. The bars at the bottom show when each source has a value.*

## Quick start

```bash
git clone https://github.com/mahdipirayesh/DuoBeat.git
cd DuoBeat
pip install -e .
python examples/estimate.py
```

```python
from duobeat import DuoBeat

model = DuoBeat()                                  # loads the network that comes with the package
out = model(ppg, acc, fs_ppg=64, fs_acc=32)        # ppg (samples,), acc (samples, 3) in g

out.time              # seconds, one value every 2 s, each for the 8 s that end there
out.hr                # heart rate in BPM
out.confidence        # probability that the heart rate is within 5 BPM of the ECG
out.reported(0.8)     # heart rate where the confidence is at least 0.8, NaN elsewhere
```

Three things to know about your signals:

1. **Units.** The accelerometer must be in g. The PPG can have any unit.
2. **Direction.** The PPG should rise when blood arrives. The raw signal of a Samsung Galaxy Watch does the opposite: pass `pulse_up=False`.
3. **Gaps.** Cut a recording at every gap longer than half a second and call the model once for each piece.

DuoBeat is a research tool and not a medical device.

## Results

All errors are mean absolute errors (MAE) against the ECG, in BPM, averaged over people. "Reported" is the share of the 8 s windows with a confidence of at least 0.8.

**People the network had never seen** (cross-validation over people, 15 folds, 3 training repeats)

| Test set | People | MAE of reported values | Reported | Within 5 BPM | MAE of every window |
|---|:-:|:-:|:-:|:-:|:-:|
| PPG-DaLiA, Empatica E4 | 15 | 1.43 ± 0.31 | 80% | 96% | 2.52 |
| GalaxyPPG, Galaxy Watch 5 | 23 | 0.89 ± 0.44 | 93% | 98% | 1.21 |
| GalaxyPPG, Empatica E4 | 23 | 0.92 ± 0.37 | 91% | 98% | 1.38 |
| SPC test set | 8 (10 recordings) | 1.27 ± 0.37 | 73% | 98% | 3.99 |

**Datasets the network had never seen.** With the whole dataset left out of training, the errors of the reported values are 1.63 (77% reported), 1.34 (94%), 1.29 (91%) and 1.40 BPM (65%), in the same order.

**Against the devices.** In the windows that DuoBeat reports, the HR computed by the device itself is much further from the ECG, and DuoBeat is closer for every single person.

| Device | People | MAE of the device | MAE of DuoBeat |
|---|:-:|:-:|:-:|
| Empatica E4, PPG-DaLiA | 15 | 7.18 | **1.44** |
| Empatica E4, GalaxyPPG | 23 | 5.54 | **0.92** |
| Galaxy Watch 5, GalaxyPPG | 21 | 2.02 | **0.82** |

**Against published methods on PPG-DaLiA**

| Method | MAE | Reported |
|---|:-:|:-:|
| [BeliefPPG](https://proceedings.mlr.press/v216/bieri23a.html) (2023) | 3.57 | 100% |
| [EnhancePPG](https://arxiv.org/abs/2412.17860) (2025) | 3.53 | 100% |
| [PCHS](https://arxiv.org/abs/2606.30156) (2026) | 3.20 | 100% |
| [KID-PPG](https://doi.org/10.1109/TBME.2024.3477275) (2025) | 2.85 | 84% |
| [CITRUS](https://arxiv.org/abs/2607.18818) (2026) | 4.24 | 62% |
| DuoBeat, confidence at least 0.8 | **1.43** | 80% |

Leaving out windows makes any method look better, so the share matters as much as the error. When DuoBeat has to give a value for every window its error is 2.52 BPM, and at the 84% of KID-PPG it is 1.53 BPM. Most of these methods were trained on PPG-DaLiA alone. Trained that way, DuoBeat has an error of 1.56 BPM (79% reported). On the SPC test set it is only ahead with rejection: for every window, methods such as BeliefPPG (3.78 BPM) are more accurate there.

![Error by activity](assets/activities.png)

*Error by activity. The numbers on the right are the shares reported.*

More tables, with every dataset and activity, are in [results/RESULTS.md](results/RESULTS.md).

## How it works

![Structure of the network](assets/architecture.png)

A network that reads HR directly from raw signals has to learn how to measure a frequency. DuoBeat does not ask for that. Its encoders only describe the situation, and the exact rate is looked up in the spectrum.

1. **Two encoders**, one for the PPG and one for the movement. Each has two convolutions and two bidirectional LSTM layers and turns the last 8 s into a short summary.
2. **Context.** Causal convolutions over the summaries of the last minute describe what the wearer is doing.
3. **Evidence.** For every candidate HR from 30 to 220 BPM the decoder looks up how strongly the PPG and the movement repeat at that rate, and how closely the two move together.
4. **Scoring.** Small convolutions score all candidates. The context tells them how to read the evidence, for example how far to trust the largest peak while the arm is swinging.
5. **Tracker.** A learned Bayes filter follows the HR from one window to the next.

The output is a probability for every HR. The reported HR is its median. The confidence is the probability within 5 BPM of that value, calibrated on validation people. Details are in [docs/METHOD.md](docs/METHOD.md).

## Trained networks

| Folder | Networks | Trained on | Use it for |
|---|:-:|---|---|
| `src/duobeat/weights` | 1 | 43 people of all four data sources | your own recordings (the default) |
| `models/folds` | 45 | 15 folds, 3 repeats | reproducing the results. Each network knows whom it has not seen |
| `models/one_model` | 3 | as the default, different validation people | one network tested on all other people |
| `models/unseen` | 9 | without PPG-DaLiA, GalaxyPPG or SPC | testing on a dataset the network has never seen |

`DuoBeat('models/folds/fold03_seed0.pt')` loads any of them. If you test on one of these public datasets, take a network from `models/folds` or `models/unseen` whose training did not include your test people. See [models/README.md](models/README.md).

## Reproduce

The tables and figures need neither the datasets nor a GPU:

```bash
pip install -e ".[dev]"
python scripts/tables.py                 # results/RESULTS.md
python scripts/figures.py                # assets/*.png
```

Everything from the raw recordings:

```bash
bash scripts/download_data.sh            # PPG-DaLiA, SPC and GalaxyPPG
python scripts/prepare_data.py --workers 8
python scripts/evaluate.py               # runs all released networks on their test people, a few minutes on a GPU
python scripts/compare_devices.py
pytest                                   # also checks that no test person was used in training
```

Training one of the 15 folds:

```bash
bash scripts/download_data.sh wildppg    # extra training people, 20 GB
python scripts/prepare_wildppg.py --workers 8
python scripts/train.py --name mine --fold 0
python scripts/evaluate.py runs/mine
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) lists the command for every result, including the ablations, and how closely you can expect to match the numbers.

## Repository

```
src/duobeat/     the package: network, data handling, splits, training, evaluation, estimator
scripts/         download, preparation, training, evaluation, tables and figures
configs/         the variants of the network that were compared
models/          57 trained networks
results/         predictions for every test window and the tables made from them
data/            ECG reference for GalaxyPPG (the raw datasets are downloaded here)
docs/            method, data, reproduction
tests/           no person on two sides, no look into the future, honest confidence
```

## Limitations

- The participants were mostly young and healthy. We cannot say how DuoBeat behaves in older people or with arrhythmias.
- The remaining large errors occur when the heart does something unusual for the activity, for example when it stays slow during exercise.
- The decoder, the training and the two confidence thresholds were fixed before the people outside our design group were predicted. Three later changes were made with test results in view: the compact encoder, turning the Galaxy Watch signal over, and leaving out an artificial sensor noise. Their effects are small, but the errors should be confirmed on recordings nobody has used yet.
- For a new device, we suggest fitting the two numbers of the confidence again on a few of its wearers. On PPG-DaLiA and GalaxyPPG, left out of training, its claims were one to three percentage points too high.
- DuoBeat has not been run on a watch yet, and its energy use has not been measured.

## Data and licence

The code is released under the [MIT licence](LICENSE). The trained networks are released under [CC BY-NC-SA 4.0](models/LICENSE.md), because their training data include WildPPG, whose licence excludes commercial use. `scripts/train.py --variant no_wildppg` trains a network without it.

The recordings come from [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia), [GalaxyPPG](https://doi.org/10.5281/zenodo.14635823), the [IEEE Signal Processing Cup 2015](https://doi.org/10.5281/zenodo.3902710) (SPC) and [WildPPG](https://github.com/eth-siplab/WildPPG). Please cite them if you use the results or the networks. [docs/DATA.md](docs/DATA.md) has the references and describes how the ECG reference was made.

## Citation

The paper is in preparation. Until it appears, please cite this repository:

```bibtex
@software{duobeat2026,
  author = {Pirayesh Shirazi Nejad, Mahdi},
  title  = {{DuoBeat}: Heart Rate from Wrist {PPG} and Movement with a Calibrated Confidence},
  year   = {2026},
  url    = {https://github.com/mahdipirayesh/DuoBeat}
}
```
