# Release verification — 2026-12-07

The organized public package was created separately from the original
development workspace. The ten distributed model artifacts were copied
without modification and their SHA-256 hashes checked against the source.
See MODEL_MANIFEST.json. No training or threshold selection was performed
as part of packaging.

The same host, Python 3.12.10 and installed dependency versions listed
in requirements.txt were used for both of the following 60-second checks.
The tests do not estimate clinical performance.

## Standalone synthetic input

Command: python verify_release.py

| Configuration | Final ECG events | Preliminary ECG events | Numeric BP updates | Calibrated BP updates | Oxygen packets |
|---|---:|---:|---:|---:|---:|
| V2 | 51 | 72 | 7 | 0 | 8 |
| V2 ECG + V4 BP | 51 | 72 | 7 | 2 | 8 |
| V3 ECG + V4 BP | 51 | 72 | 7 | 2 | 8 |

Passed: frozen hashes, V2 ECG decision timestamps/probabilities/flags
identical with V4 BP, preliminary resolution events, pressure ordering
and research-only alert settings, SpO₂ input, future timestamp rejection,
calibration reset and JSON-safe output.

## Local public ECG replay

Command: python verify_release.py --record PATH_TO_MITDB/103

The ECG was obtained locally from MIT-BIH record 103; PPG and SpO₂ were
still simulated. The recording is not redistributed in this package.

| Configuration | Final ECG events | Preliminary ECG events | Numeric BP updates | Calibrated BP updates | Oxygen packets |
|---|---:|---:|---:|---:|---:|
| V2 | 46 | 66 | 14 | 0 | 8 |
| V2 ECG + V4 BP | 46 | 66 | 14 | 8 | 8 |
| V3 ECG + V4 BP | 46 | 66 | 14 | 8 | 8 |

All three configurations passed the engineering checks. V2 ECG output
was again identical with or without the V4 BP candidate. No device
hardware, user study, blood-pressure reference instrument or physical
oximeter was used in these packaging checks.
