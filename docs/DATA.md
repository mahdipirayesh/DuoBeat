# Data

| Dataset | People | Device | What they did | Used for | Licence |
|---|:-:|---|---|---|---|
| PPG-DaLiA | 15 | Empatica E4 | daily life: sitting, stairs, table soccer, cycling, driving, lunch, walking, desk work | training and testing | CC BY 4.0 |
| GalaxyPPG | 23 | Galaxy Watch 5 and Empatica E4 | rest, mental tasks, typing, standing, treadmill | training and testing | CC BY 4.0 |
| SPC, training set | 12 | wristband | treadmill | training and testing | CC BY 4.0 |
| SPC, test set | 8 | wristband | mostly arm exercise, 10 recordings | testing only | CC BY 4.0 |
| WildPPG | 16 | wrist device | a day outdoors | training only | CC BY-NC-SA 4.0 |

`scripts/download_data.sh` puts them into `data/`. To keep them elsewhere, set `DUOBEAT_DATA`. The scripts expect

```
data/PPG_DaLiA/PPG_FieldStudy/S1 ... S15
data/IEEEPPG/IEEEPPG_TRAIN.ts, IEEEPPG_TEST.ts
data/GalaxyPPG/Dataset/P01 ... P24
data/WildPPG/WildPPG_Part_*.mat
```

## Preparation

`scripts/prepare_data.py` writes one file per continuous recording to `cache/`: PPG and acceleration at 32 Hz, and the reference HR. Missing data are not filled and not masked. A recording is cut at every gap longer than 0.5 s. P01 of GalaxyPPG has no watch data and is left out.

The clock of the E4 in GalaxyPPG is aligned with the watch by comparing the movement recorded by the two devices.

## ECG reference

Every value describes the same 8 s as the input window.

- **PPG-DaLiA and SPC** come with ECG heart rates.
- **GalaxyPPG** comes with the raw ECG of a Polar H10 chest strap. The files in [data/galaxyppg_reference](../data/galaxyppg_reference) hold the HR we derived from it, one value per second: R peaks found with NeuroKit2, seconds left out in which the result differs from the strap's own HR by more than 15 BPM. This is the reference of Pirayesh Shirazi Nejad et al., [arXiv:2612.26273](https://arxiv.org/abs/2612.26273).
- **WildPPG**: R peaks of the chest ECG, found by `scripts/prepare_wildppg.py`. Only windows with regular beats are used.

Columns of the GalaxyPPG files: `t_unix` (centre of the 8 s), `ecg_hr`, `ecg_hr_valid`, `in_protocol` (inside the study protocol, used for testing), `session` and `category` (activity), `treadmill_label`, `watch_hr` (HR the watch showed its wearer).

**Known error.** For part of the treadmill session of P15 the ECG reference stays near 126 BPM while the person jogs and runs. It is wrong there. We kept these windows in all tables, so the treadmill errors include them.

## Splits

[splits.py](../src/duobeat/splits.py) is the only place that decides who is trained on and who is tested. The unit is always the person. Both devices of a GalaxyPPG participant stay on the same side. The SPC archive does not say which test recordings belong to the same person, so none of them is ever trained or validated on.

## References

- A. Reiss, I. Indlekofer, P. Schmidt, K. Van Laerhoven, "Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks", *Sensors* 19(14), 2019. [doi:10.3390/s19143079](https://doi.org/10.3390/s19143079)
- S. Park, D. Zheng, U. Lee, "A PPG Signal Dataset Collected in Semi-Naturalistic Settings Using Galaxy Watch", *Scientific Data* 12, 892, 2025. [doi:10.1038/s41597-025-05152-z](https://doi.org/10.1038/s41597-025-05152-z)
- Z. Zhang, Z. Pi, B. Liu, "TROIKA: A General Framework for Heart Rate Monitoring Using Wrist-Type Photoplethysmographic Signals During Intensive Physical Exercise", *IEEE Trans. Biomed. Eng.* 62(2), 2015. [doi:10.1109/TBME.2014.2359372](https://doi.org/10.1109/TBME.2014.2359372)
- C. W. Tan, C. Bergmeir, F. Petitjean, G. I. Webb, "Time Series Extrinsic Regression", *Data Mining and Knowledge Discovery* 35, 2021 (the archive with the SPC recordings). [doi:10.1007/s10618-021-00745-9](https://doi.org/10.1007/s10618-021-00745-9)
- M. Meier, B. U. Demirel, C. Holz, "WildPPG: A Real-World PPG Dataset of Long Continuous Recordings", *NeurIPS Datasets and Benchmarks*, 2024. [arXiv:2412.17540](https://arxiv.org/abs/2412.17540)
