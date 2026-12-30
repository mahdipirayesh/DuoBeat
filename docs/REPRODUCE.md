# Reproducing the results

Python 3.10 or newer. The results were made with PyTorch 2.11, NumPy 2.2, SciPy 1.15 and pandas 2.3 (`requirements.txt` has the exact versions).

## From the stored predictions

`results/windows/*.csv.gz` has the HR and the confidence of every network for every test window, next to the ECG.

| Command | Result |
|---|---|
| `python scripts/tables.py` | all tables in `results/RESULTS.md` and `results/tables/` |
| `python scripts/figures.py` | the figures of the README |

## From the released networks

Download and prepare the data (`scripts/download_data.sh`, `scripts/prepare_data.py`), then

| Command | Result |
|---|---|
| `python scripts/evaluate.py` | runs the 57 networks, writes `results/windows/{folds,one_model,unseen}.csv.gz` |
| `python scripts/evaluate.py models/folds --out folds_8bit --bits 8` | weights rounded to 8 bits. The errors of the reported values change by less than 0.01 BPM |
| `python scripts/compare_devices.py` | HR of the Empatica E4 and the Galaxy Watch on the same windows |

Each set takes about a minute on a GPU. A processor works too and takes longer.

## From scratch

Prepare WildPPG as well (`scripts/download_data.sh wildppg`, `scripts/prepare_wildppg.py`), then

| Result | Commands |
|---|---|
| People never seen (3 repeats of 15 folds) | `python scripts/train.py --name mine --seed 0`, the same with `--seed 1` and `--seed 2` |
| One network for everybody | `python scripts/train.py --name one --protocol one_model` |
| Dataset never seen | `python scripts/train.py --name unseen_dalia --exclude dalia --fold 0,1,2`, also `galaxy` and `ieee` |
| An ablation | `python scripts/train.py --name ppg_only --variant ppg_only` ([configs/variants.json](../configs/variants.json) lists them all) |

and `python scripts/evaluate.py runs/NAME` for each. One fold takes about 20 minutes on a GPU. Folds are independent, so they can run on several GPUs at once. [scripts/train_slurm.sh](../scripts/train_slurm.sh) shows how on a Slurm cluster. Interrupted runs continue where they stopped.

## How close will it be?

- **Stored predictions**: the same numbers.
- **Released networks**: the errors of the reported values agree with the paper to 0.01 BPM. The error of every window on the SPC test set is 3.99 here and 4.01 BPM in the paper, because the released weights are stored in half precision and one hard recording dominates that mean. The results also depend slightly on the hardware. This matters most where a person has hardly any reported window: walking on PPG-DaLiA is 3.27 here and 3.21 BPM in the paper.
- **Training again**: GPU sums differ from run to run, so a new network is as different from ours as two of our repeats are from each other.

## What is not here

Two analyses of the paper are not part of this repository: the test of how much HR information the summaries of the encoders hold (linear probes), and the study of how the errors relate to the HR that is typical for an activity.
