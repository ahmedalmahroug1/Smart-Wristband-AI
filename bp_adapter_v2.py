"""Project-owned host-side BP adapter, initially integrated beside Cardia.

The learned BP estimator belongs to the project's V2 research path, not to
Cardia's upstream firmware. The computations below are unchanged.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib

_WORKSPACE_ROOT = Path(__file__).resolve().parent
if not (_WORKSPACE_ROOT / "smart_wristband_v2.py").is_file():
    raise ImportError(
        "Cardia BP integration expects smart_wristband_v2.py at the workspace root"
    )
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from smart_wristband_v2 import (  # noqa: E402
    MODEL_FS,
    WINDOW_SAMPLES,
    _as_signal,
    _resample,
    extract_vital_features,
    make_bp_calibration,
)


DEFAULT_MODEL_DIR = _WORKSPACE_ROOT / "models_v2"


class CardiaBloodPressure:
    """Estimate SBP/DBP and attach it to the output from Cardia.

    The BP model expects synchronized ECG and PPG. It processes the latest
    eight seconds after resampling to 125 Hz. ECG channel 2 is optional because
    the BP model itself was trained from one ECG lead.
    """

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "bp_model.joblib").is_file():
            raise FileNotFoundError(
                f"BP model not found: {self.model_dir / 'bp_model.joblib'}"
            )
        self._bundle = joblib.load(self.model_dir / "bp_model.joblib")

    def estimate(
        self,
        ecg_channel_1: Iterable[float],
        ppg: Iterable[float],
        ecg_channel_2: Iterable[float] | None = None,
        *,
        fs: int = MODEL_FS,
        bp_calibration: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Return a BP estimate for one synchronized ECG/PPG window."""
        features, lead_used = self._features(ecg_channel_1, ppg, ecg_channel_2, fs)
        bundle = self._bundle
        x = pd.DataFrame([{name: features[name] for name in bundle["features"]}])
        systolic = float(bundle["models"]["SBP"].predict(x)[0])
        diastolic = float(bundle["models"]["DBP"].predict(x)[0])
        calibrated = bp_calibration is not None
        if calibrated:
            if bp_calibration.get("ecg_lead_used") != lead_used:
                raise ValueError("Calibration must use the same ECG lead as prediction")
            offsets = [float(bp_calibration[key]) for key in ("sbp_offset", "dbp_offset")]
            if not np.isfinite(offsets).all():
                raise ValueError("Calibration offsets must be finite")
            systolic += offsets[0]
            diastolic += offsets[1]
        if not np.isfinite([systolic, diastolic]).all() or not (systolic > diastolic > 0):
            raise ValueError("BP estimate is invalid; no pressure reading is available")
        return {
            "systolic_mmHg": systolic,
            "diastolic_mmHg": diastolic,
            "display_mmHg": f"{round(systolic)}/{round(diastolic)}",
            "calibrated": calibrated,
            "status": "CALIBRATED_RESEARCH_ESTIMATE" if calibrated else "UNCALIBRATED_RESEARCH_ONLY",
            "alerts_enabled": False,
            "alerts": [],
            "heart_rate_bpm": round(features["hr_bpm"], 1),
            "pulse_arrival_time_ms": round(features["pat_peak_mean_ms"], 1),
            "ecg_lead_used": lead_used,
            "ecg_channels_provided": 1 if ecg_channel_2 is None else 2,
            "window_seconds": WINDOW_SAMPLES / MODEL_FS,
            "units": "mmHg",
        }

    @staticmethod
    def _features(ecg_channel_1, ppg, ecg_channel_2, fs):
        """Exactly the same one-lead feature path for calibration and prediction."""
        if not isinstance(fs, (int, np.integer)) or fs <= 0:
            raise ValueError("Sampling rate must be a positive integer")
        ppg_signal = _as_signal(ppg, "PPG")
        ppg_signal = _resample(ppg_signal, fs)[-WINDOW_SAMPLES:]
        if len(ppg_signal) < WINDOW_SAMPLES:
            raise ValueError("At least 8 seconds of PPG are required")
        raw_ppg_length = np.asarray(ppg).size
        failures = []
        for index, raw in enumerate((ecg_channel_1, ecg_channel_2), start=1):
            if raw is None:
                continue
            try:
                ecg = _as_signal(raw, f"ECG channel {index}")
                if len(ecg) != raw_ppg_length:
                    raise ValueError("ECG and PPG must be synchronized and have equal lengths")
                ecg = _resample(ecg, fs)[-WINDOW_SAMPLES:]
                return extract_vital_features(ecg, ppg_signal, MODEL_FS), index
            except ValueError as exc:
                failures.append(str(exc))
        raise ValueError("No usable ECG/PPG window: " + "; ".join(failures))

    def calibrate_from_cuff(
        self,
        ecg_channel_1: Iterable[float],
        ppg: Iterable[float],
        reference_sbp_mmHg: float,
        reference_dbp_mmHg: float,
        ecg_channel_2: Iterable[float] | None = None,
        *,
        fs: int = MODEL_FS,
    ) -> dict[str, float]:
        """Create the existing personalization offsets from a real cuff reading."""
        reference_sbp_mmHg = float(reference_sbp_mmHg)
        reference_dbp_mmHg = float(reference_dbp_mmHg)
        if not (70 <= reference_sbp_mmHg <= 250):
            raise ValueError("Reference SBP must be between 70 and 250 mmHg")
        if not (30 <= reference_dbp_mmHg <= 150):
            raise ValueError("Reference DBP must be between 30 and 150 mmHg")
        if reference_sbp_mmHg <= reference_dbp_mmHg:
            raise ValueError("Reference SBP must exceed reference DBP")

        features, lead_used = self._features(ecg_channel_1, ppg, ecg_channel_2, fs)
        calibration = make_bp_calibration(
            self._bundle,
            features,
            reference_sbp_mmHg,
            reference_dbp_mmHg,
        )
        return {**calibration, "ecg_lead_used": lead_used}

    def add_to_report(
        self,
        cardia_report: Mapping[str, Any],
        ecg_channel_1: Iterable[float],
        ppg: Iterable[float],
        ecg_channel_2: Iterable[float] | None = None,
        *,
        fs: int = MODEL_FS,
        bp_calibration: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Return a Cardia report copy with a nested ``blood_pressure`` result."""
        merged = dict(cardia_report)
        merged["blood_pressure"] = self.estimate(
            ecg_channel_1,
            ppg,
            ecg_channel_2,
            fs=fs,
            bp_calibration=bp_calibration,
        )
        return merged
