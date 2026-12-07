# Wristband V3 — isolated research experiment

**Not the selected release.** The existing `wristband_stream.py` and its V2 artifacts remain intact. This directory contains candidates that must be evaluated before any deployment selection changes.

Handoff note: this is the historical experiment record. Raw datasets, the
private backup and development environment mentioned below are not shipped in
the organized repository. Use docs/REPRODUCIBILITY.md and verify_release.py.

## Backup

`backups/Wristband_V2_before_v3_2026-12-07.zip` was created before the experiments. It includes source, models, evaluation reports, upstream code, and the two original ECG datasets. The Python environment (`.ecg_env`) remains in place; caches and unrelated coursework are excluded. The archive CRC checks and critical file hashes were verified.

SHA-256: `0402dfd5d4e43da658ed120064b425aeff4ee3895af53aec34a2466bae3c15d8`.

## Evaluation protocol

1. Select a two-lead detector using only eight historical MIT-BIH validation records and thirteen reserved SVDB development records. Compare whole recordings and fixed 60-second windows. Multiple earlier V2 experiments used SVDB, so it is not called a fresh test here.
2. Train the V3 classification heads using the 33 original MIT-BIH training records and 65 SVDB development records. Correct the flutter-wave/non-beat and unknown-beat label handling; train separate research subtypes for supraventricular, ventricular, fusion and paced beats. Use lead-symmetric features. Select decision thresholds on validation only.
3. Freeze weights. Compare against the same seven MIT-BIH historical records and all 75 recordings in [INCART](https://physionet.org/content/incartdb/1.0.0/), an independent external database not previously used in the project. Use its II and V1 leads. Run [NSTDB](https://physionet.org/content/nstdb/1.0.0/) as a separate noise stress test, not as an independent patient test (it is derived from MIT-BIH 118 and 119).
4. Replay historical ECG in one-second packets through the actual experimental dual-stage stream. Keep final and provisional scores separate. Resolution events explicitly confirm/revise/expire preliminary beat IDs.
5. Compare V2 and V3 blood-pressure models on the same untouched [PulseDB](https://github.com/pulselabteam/PulseDB) VitalDB AAMI subset. The author's CalBased subset is repurposed only as this project's development pool. Exclude any test-subject overlap and split remaining subjects before training. Extract features from the same eight-second ECG/PPG window used at runtime; never use the ABP waveform or its labels as model inputs. Published SBP/DBP values are the targets.
6. Do not claim hardware or clinical validation; actual device hardware is not available to this experiment.

## Retention rule

The full V3 ECG path is eligible to replace V2 only if it preserves the historical five- and seven-record streaming accuracy of both stages, improves external INCART macro-F1 without a material sensitivity loss, and stays within real-time processing/latency bounds. The BP candidate must reduce both SBP and DBP mean absolute error on the same held-out segments without materially reducing coverage. If the full candidate fails, V2 remains selected. Individual experimental improvements are reported separately; an unvalidated module must not silently become the default.

Run from the workspace root using the existing Python environment:

```powershell
python -m experiments_v3.select_detector
python -m experiments_v3.train_v3_ecg
python -m experiments_v3.evaluate_v3_ecg --include-noise
python -m experiments_v3.evaluate_v3_stream
python -m experiments_v3.train_bp_v3
```

For a deliberate experimental run with a connected serial source, use `python -m experiments_v3.wristband_v3 --port COM3 --ecg v3 --bp v3`. The `--ecg v2` and `--bp v2` switches let the original weights be retained independently. The V2 entry point is not redirected.

All generated models and reports stay under `experiments_v3/artifacts/`. Existing V2 evaluation files are never overwritten.

## Results and retention decision

| Test | V2 | V3 |
|---|---:|---:|
| MIT-BIH five records, offline confirmation accuracy | 97.95% | 97.96% |
| MIT-BIH five records, streaming confirmation | 96.67% | 96.90% |
| MIT-BIH five records, streaming preliminary | 97.13% | 97.67% |
| MIT-BIH seven records, streaming confirmation | 89.17% | 94.83% |
| MIT-BIH seven records, streaming preliminary | 90.61% | 95.56% |
| INCART 75 records, offline confirmation | 81.08% | 96.03% |
| INCART fixed 4-patient streaming sample, confirmation | 90.91% | 91.87% |
| INCART fixed 4-patient streaming sample, preliminary | 90.48% | 93.17% |
| NSTDB noise stress, confirmation | 61.24% | 76.78% |
| MIT-BIH five records, swapped leads (offline) | 92.73% | 97.96% |
| PulseDB common 635 segments, SBP MAE | 25.67 | 23.92 mmHg |
| PulseDB common 635 segments, DBP MAE | 16.77 | 14.68 mmHg |

The new ECG candidate improved every headline accuracy comparison. However, INCART abnormal-beat sensitivity decreased from 93.12% to 91.06% (2.06 percentage points), slightly exceeding the predetermined maximum decline of 2 points, even as abnormal precision improved from 52.30% to 80.48% and macro-F1 from 79.95% to 91.89%. All other eight automatic retention checks passed. The active V2 release is therefore unchanged. `artifacts/retention_decision.json` records the decision. V3's BP errors remain too high to claim reliable absolute pressure, and the hardware has not been clinically tested.

The V3 integration smoke test passed with real ECG, synthetic PPG, independent SpO2 packets, preliminary-beat reconciliation, oxygen timestamp validation and calibration reset. It is not a sensor accuracy test. The V2 model/source hashes match the backup, and a complete 579-file archive comparison found no altered or missing files.
