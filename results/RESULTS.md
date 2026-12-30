# Results

Written by `scripts/tables.py`. MAE in BPM. Reported: share of the windows with a confidence of at least 0.8.

## People the network had never seen

Cross-validation over people, 15 folds and 3 training repeats (`models/folds`).

| Test set | Recordings | MAE of the reported values | Median | Reported | Within 5 BPM | More than 10 BPM off | MAE of every window |
|---|---|---|---|---|---|---|---|
| PPG-DaLiA | 15 | 1.43 ± 0.31 | 1.42 | 80% | 96% | 0.4% | 2.52 ± 1.48 |
| GalaxyPPG, Galaxy Watch | 23 | 0.89 ± 0.44 | 0.81 | 93% | 98% | 0.3% | 1.21 ± 0.53 |
| GalaxyPPG, E4 | 23 | 0.92 ± 0.37 | 0.88 | 91% | 98% | 0.3% | 1.38 ± 0.70 |
| SPC test | 10 | 1.27 ± 0.37 | 1.20 | 73% | 98% | 0.4% | 3.99 ± 5.88 |

## Datasets the network had never seen

The whole dataset, all people and devices, was left out of training (`models/unseen`).

| Test set | Recordings | MAE of the reported values | Median | Reported | Within 5 BPM | More than 10 BPM off | MAE of every window |
|---|---|---|---|---|---|---|---|
| PPG-DaLiA | 15 | 1.63 ± 0.39 | 1.62 | 77% | 95% | 0.6% | 3.12 ± 1.85 |
| GalaxyPPG, Galaxy Watch | 23 | 1.34 ± 0.45 | 1.30 | 94% | 96% | 1.0% | 1.70 ± 0.64 |
| GalaxyPPG, E4 | 23 | 1.29 ± 0.42 | 1.29 | 91% | 97% | 1.0% | 1.89 ± 0.92 |
| SPC test | 10 | 1.40 ± 0.64 | 1.28 | 65% | 98% | 0.9% | 5.22 ± 4.66 |

## One network for all datasets

Trained once on a fixed group of people and tested on everybody else (`models/one_model`).

| Test set | Recordings | MAE of the reported values | Median | Reported | Within 5 BPM | More than 10 BPM off | MAE of every window |
|---|---|---|---|---|---|---|---|
| PPG-DaLiA | 8 | 1.64 ± 0.48 | 1.55 | 83% | 95% | 0.7% | 2.69 ± 1.80 |
| GalaxyPPG, Galaxy Watch | 12 | 0.97 ± 0.62 | 0.81 | 94% | 97% | 0.6% | 1.33 ± 0.71 |
| GalaxyPPG, E4 | 12 | 0.97 ± 0.44 | 0.89 | 92% | 98% | 0.6% | 1.43 ± 0.68 |
| SPC test | 10 | 1.41 ± 0.52 | 1.32 | 72% | 96% | 0.6% | 4.09 ± 5.12 |

## Activities, PPG-DaLiA

| Activity | People | MAE of the reported values | Reported | MAE of every window |
|---|---|---|---|---|
| sitting | 15 | 0.94 | 97% | 1.08 |
| working | 14 | 1.19 | 92% | 1.40 |
| cycling | 15 | 1.27 | 84% | 2.44 |
| stairs | 15 | 1.48 | 64% | 5.68 |
| lunch | 14 | 1.51 | 84% | 2.01 |
| driving | 15 | 1.60 | 83% | 2.04 |
| transient | 15 | 1.65 | 72% | 2.91 |
| table soccer | 15 | 2.18 | 55% | 3.25 |
| walking | 14 | 3.27 | 67% | 4.85 |

## Activities, GalaxyPPG, Galaxy Watch

| Activity | People | MAE of the reported values | Reported | MAE of every window |
|---|---|---|---|---|
| standing | 23 | 0.74 | 98% | 0.85 |
| rest | 23 | 0.76 | 97% | 0.91 |
| typing | 23 | 0.80 | 86% | 1.39 |
| stress/cognitive | 23 | 0.84 | 96% | 0.96 |
| transition | 23 | 1.25 | 85% | 1.93 |
| treadmill walking | 23 | 1.47 | 82% | 1.79 |
| treadmill jogging | 23 | 1.99 | 85% | 2.63 |
| treadmill running | 23 | 3.23 | 79% | 3.91 |

## Activities, GalaxyPPG, E4

| Activity | People | MAE of the reported values | Reported | MAE of every window |
|---|---|---|---|---|
| rest | 23 | 0.76 | 96% | 0.93 |
| stress/cognitive | 23 | 0.78 | 97% | 0.94 |
| standing | 23 | 0.80 | 97% | 0.96 |
| typing | 23 | 0.91 | 87% | 1.44 |
| transition | 23 | 1.31 | 80% | 2.21 |
| treadmill walking | 23 | 1.41 | 75% | 1.92 |
| treadmill jogging | 23 | 3.04 | 72% | 4.11 |
| treadmill running | 23 | 4.01 | 62% | 5.71 |

## Is the confidence honest?

Average distance between the stated probability and how often the HR really was within 5 BPM, in percentage points.

| Test set | Distance |
|---|---|
| PPG-DaLiA | 0.7 |
| GalaxyPPG, Galaxy Watch | 0.4 |
| GalaxyPPG, E4 | 0.8 |
| SPC test | 3.1 |

![Confidence against the share that was right](../assets/calibration.png)

## Error against the share reported

![Error against the share of the windows reported](../assets/error_share.png)

## Against the heart rate of the devices

Same windows for both: those DuoBeat reports and the device has a value for (`scripts/compare_devices.py`).

| Device | Recordings | MAE of the device | MAE of DuoBeat | DuoBeat better for |
|---|---|---|---|---|
| Empatica E4, PPG-DaLiA | 15 | 7.18 | 1.44 | 15 of 15 |
| Empatica E4, GalaxyPPG | 23 | 5.54 | 0.92 | 23 of 23 |
| Galaxy Watch 5, GalaxyPPG | 21 | 2.02 | 0.82 | 21 of 21 |
