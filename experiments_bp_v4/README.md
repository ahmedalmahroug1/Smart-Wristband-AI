# Blood pressure V4 — independent research candidate

The existing V2/V3 ECG and pressure models remain available. This experiment changes only the pressure path.

## Architecture

- Inputs: eight seconds of synchronized ECG and PPG at the device sampling rate, resampled to 125 Hz. No new sensor or mandatory demographic input.
- Features: normalized pulse morphology, timing, pulse-template statistics, PPG derivative/acceleration, spectral features, and automatically extracted ECG–PPG arrival-time statistics, in addition to the V3 features.
- Uncalibrated: validation-selected HistGradientBoosting/LightGBM blend, with a compact residual waveform+feature neural network contributing 25% of the final uncalibrated estimate for both targets. The neural model alone did not outperform the trees.
- Optional reference: an additional LightGBM model learns from paired windows of the same development subjects. It receives the external reference SBP/DBP and corresponding waveform features, and combines its estimate with a learned offset. A separate anchored-delta candidate was tested; validation selected zero weight for it, so it does not change the chosen reference model.
- The reference mode may combine up to five supplied references from the same person and ECG lead. It does not assert that more references always improve accuracy. Session reset clears calibration. Pressure alerts remain disabled.

## Data separation

Development uses the same 1,035 training and 258 validation subjects from the public [PulseDB VitalDB supplementary subset](https://github.com/pulselabteam/PulseDB), with additional windows sampled only from these subjects. 20,679 windows were chosen and 19,600 usable windows extracted. The published SBP/DBP labels are targets only; ABP is never a model input. The historical AAMI benchmark is separately reported; the CalFree test sample excludes all development subjects and historical AAMI subjects. Optional reference tests supply one specified reference BP per subject and exclude the reference window from scoring. Published subset ordering is not guaranteed to be a real cuff timeline.

## Initial measured results

On development validation, V4's tree estimator had approximately 13.07/8.26 mmHg SBP/DBP MAE on the reference-eligible windows. The chosen reference-assisted path lowered this to 11.01/6.60 mmHg. On the historical AAMI comparison (635 common valid windows, 116 subjects), uncalibrated V2 had 25.67/16.77, V3 had 23.92/14.68, and the validation-selected V4 waveform blend had 21.32/13.80 mmHg. On the 519 common non-reference windows, V3's conventional calibration offset had 15.78/10.05 and V4's learned reference path had 13.18/7.76 mmHg. These are historical, not fresh independent results.

The additional [Pulse Transit Time PPG Dataset](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/) diagnostic uses fixed eight-second sitting clips from 22 healthy volunteers with near-start/end cuff references. On 32 common clips, the V4 waveform blend improved DBP relative to V3 but worsened SBP (18.68/7.27 versus 14.97/15.43 mmHg). With a start-reference and end estimate, only 13 subjects had common valid inputs; V4 estimated 11.87/4.72, while V3 estimated 8.59/5.47 mmHg. The cuff readings are at activity boundaries, not synchronized beat-level references, and this is a small domain-transfer diagnostic, not clinical validation.

## Final independent CalFree evaluation

The downloaded public VitalDB CalFree file contained 57,600 segments. A fixed sample of ten segments per subject across all 144 eligible subjects was extracted without selecting by BP or prediction accuracy; 1,365 of 1,440 windows were valid for all models. No subject overlapped the development or historical AAMI sets. No model or blend weights were selected using these test labels.

| Common-window MAE (mmHg) | SBP | DBP |
|---|---:|---:|
| V2 without reference | 17.12 | 9.33 |
| V3 without reference | 13.78 | 8.75 |
| V4 selected without reference | 13.12 | 8.47 |
| V3 classic one-reference offset (same 1,221 reference-eligible windows) | 13.80 | 7.90 |
| V4 selected one-reference estimate (same 1,221 windows) | 10.49 | 6.32 |

On the exact same 645 later windows where five reference samples were available, V4 achieved 10.56/6.23 with one reference, 9.82/5.48 with three, and 9.43/5.31 mmHg with five. Each reference window was excluded from scoring. These are simulated external references from dataset labels, not measurements using the project's physical hardware.

All four prespecified improvement checks passed on the CalFree sample. Coverage was equal across V2, V3 and V4 (1,365/1,440) and no predicted SBP/DBP pair violated the ordering check. V4 is the recommended pressure research candidate for opt-in integration; the original launch path and ECG weights are unchanged because the small wearable transfer experiment was mixed and clinical hardware verification is outstanding. Full metrics: `artifacts/evaluation_v4.json`.

## Reproducibility / opt-in integration

```powershell
python -m experiments_bp_v4.train_bp_v4
python -m experiments_bp_v4.bp_wave_model
python -m experiments_bp_v4.train_delta_v4
python -m experiments_bp_v4.evaluate_bp_v4
python -m experiments_bp_v4.evaluate_wearable
python verify_release.py
```

For an explicit experimental integration with the original ECG, the entry point is `python -m experiments_v3.wristband_v3 --ecg v2 --bp v4_selected`. Use `--ecg v3` only if intentionally evaluating that ECG candidate. There is no automatic replacement of the original V2 release. The integration test confirmed the original ECG decision timestamps and probabilities were unchanged. Real-hardware pressure validation against an appropriate cuff is still required; estimates must not be used to diagnose or manage blood pressure.
