"""Research prototype for a two-lead ECG + PPG + optional SpO2 wristband.

Training and inference share signal preparation and feature functions. The
module reports held-out metrics and does not treat public-dataset results as
proof of clinical or on-device accuracy.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import h5py
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt
from scipy.io import loadmat
from scipy.stats import kurtosis, skew
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


LOG = logging.getLogger("smart_wristband_v2")
MODEL_FS = 125
WINDOW_SECONDS = 8
WINDOW_SAMPLES = MODEL_FS * WINDOW_SECONDS

BP_FEATURES = [
    "pat_peak_mean_ms",
    "pat_peak_std_ms",
    "pat_slope_mean_ms",
    "hr_bpm",
    "rr_mean_ms",
    "sdnn_ms",
    "rmssd_ms",
    "ppg_std",
    "ppg_skew",
    "vpg_max",
    "vpg_min",
    "apg_max",
    "apg_min",
]

NORMAL_BEATS = {"N", "L", "R", "e", "j"}
ABNORMAL_BEATS = {"V", "A", "a", "J", "S", "E", "F", "/", "f", "Q"}


@dataclass(frozen=True)
class AlertLimits:
    """Prototype alert limits; tune and validate for the intended population."""

    spo2_review: float = 92.0
    spo2_urgent: float = 90.0
    hr_low_review: float = 50.0
    hr_high_review: float = 110.0
    hr_low_urgent: float = 40.0
    hr_high_urgent: float = 130.0
    sbp_low_review: float = 90.0
    sbp_high_review: float = 160.0
    sbp_high_urgent: float = 180.0
    dbp_high_urgent: float = 120.0


def _as_signal(values: Iterable[float], name: str) -> np.ndarray:
    signal = np.asarray(values, dtype=np.float64).reshape(-1)
    if signal.size < 32:
        raise ValueError(f"{name} is too short")
    finite = np.isfinite(signal)
    if finite.mean() < 0.90:
        raise ValueError(f"{name} contains too many missing or infinite values")
    if not finite.all():
        positions = np.arange(signal.size)
        signal[~finite] = np.interp(positions[~finite], positions[finite], signal[finite])
    if np.std(signal) < 1e-10:
        raise ValueError(f"{name} is flat")
    return signal


def _resample(signal: np.ndarray, source_fs: int, target_fs: int = MODEL_FS) -> np.ndarray:
    if source_fs <= 0 or target_fs <= 0:
        raise ValueError("Sampling rates must be positive integers")
    if source_fs == target_fs:
        return np.asarray(signal, dtype=np.float64)
    divisor = int(np.gcd(int(source_fs), int(target_fs)))
    return resample_poly(signal, target_fs // divisor, source_fs // divisor)


def _bandpass(signal: np.ndarray, fs: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = fs / 2.0
    low = max(float(low_hz), 0.05)
    high = min(float(high_hz), nyquist * 0.95)
    if low >= high:
        raise ValueError(f"Invalid bandpass {low_hz}-{high_hz} Hz for {fs} Hz data")
    sos = butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def _robust_normalize(signal: np.ndarray) -> np.ndarray:
    center = float(np.median(signal))
    scale = float(np.percentile(signal, 95) - np.percentile(signal, 5))
    return (signal - center) / max(scale, 1e-8)


def _choose_polarity_peaks(
    signal: np.ndarray, fs: int, distance_seconds: float, prominence_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    distance = max(1, int(distance_seconds * fs))
    prominence = max(float(np.std(signal)) * prominence_fraction, 1e-8)
    candidates = []
    for oriented in (signal, -signal):
        peaks, properties = find_peaks(oriented, distance=distance, prominence=prominence)
        prominences = properties.get("prominences", np.empty(0))
        if len(peaks):
            score = float(np.median(prominences)) * np.sqrt(len(peaks))
            candidates.append((score, peaks, prominences))
    if not candidates:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    _, peaks, strengths = max(candidates, key=lambda candidate: candidate[0])
    return peaks.astype(int), strengths.astype(float)


def detect_r_peaks(
    ecg_primary: np.ndarray,
    ecg_secondary: np.ndarray | None,
    fs: int,
    *,
    already_filtered: bool = False,
) -> np.ndarray:
    """Detect R peaks from both leads and merge detections within 80 ms."""
    leads = [ecg_primary] + ([] if ecg_secondary is None else [ecg_secondary])
    detections: list[tuple[int, float]] = []
    for lead in leads:
        filtered = lead if already_filtered else _bandpass(lead, fs, 5.0, min(25.0, fs * 0.40))
        peaks, strengths = _choose_polarity_peaks(filtered, fs, 0.30, 0.45)
        detections.extend((int(index), float(strength)) for index, strength in zip(peaks, strengths))
    if not detections:
        return np.empty(0, dtype=int)

    detections.sort(key=lambda item: item[0])
    tolerance = max(1, int(0.08 * fs))
    clusters: list[list[tuple[int, float]]] = []
    for item in detections:
        if not clusters or item[0] - clusters[-1][-1][0] > tolerance:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    return np.asarray([max(cluster, key=lambda item: item[1])[0] for cluster in clusters], dtype=int)


def detect_r_peaks_xqrs(ecg_primary: np.ndarray, ecg_secondary: np.ndarray, fs: int) -> np.ndarray:
    """Run WFDB's adaptive XQRS detector on each ECG lead and merge detections."""
    try:
        from wfdb.processing import xqrs_detect
    except ImportError as exc:
        raise ImportError("Install wfdb to run the dual-lead XQRS detector: pip install wfdb") from exc

    detections: list[int] = []
    for lead in (ecg_primary, ecg_secondary):
        signal = _as_signal(lead, "ECG lead")
        try:
            peaks = xqrs_detect(signal, fs=fs, verbose=False)
        except Exception:
            peaks = np.empty(0, dtype=int)
        detections.extend(int(peak) for peak in peaks)

    if not detections:
        return np.empty(0, dtype=int)
    detections.sort()
    tolerance = max(1, int(0.08 * fs))
    clusters: list[list[int]] = []
    for peak in detections:
        if not clusters or peak - clusters[-1][-1] > tolerance:
            clusters.append([peak])
        else:
            clusters[-1].append(peak)
    return np.asarray([int(np.median(cluster)) for cluster in clusters], dtype=int)


def _detect_ppg_peaks(ppg: np.ndarray, fs: int) -> np.ndarray:
    peaks, _ = _choose_polarity_peaks(ppg, fs, 0.32, 0.20)
    return peaks


def extract_vital_features(
    ecg_primary: Iterable[float],
    ppg: Iterable[float],
    fs: int = MODEL_FS,
    ecg_secondary: Iterable[float] | None = None,
    *,
    prefiltered: bool = False,
) -> dict[str, float]:
    """Extract the shared ECG/PPG feature set used by BP training and inference.

    ECG-to-PPG peak delay is named PAT (pulse arrival time), because it includes
    the pre-ejection period and is not a direct measurement of PTT.
    """
    ecg1 = _as_signal(ecg_primary, "ECG channel 1")
    ecg2 = None if ecg_secondary is None else _as_signal(ecg_secondary, "ECG channel 2")
    ppg_signal = _as_signal(ppg, "PPG")
    if ecg2 is not None and len(ecg2) != len(ecg1):
        raise ValueError("ECG channels must be time-aligned and have equal lengths")
    if len(ppg_signal) != len(ecg1):
        raise ValueError("ECG and PPG windows must have equal lengths")

    r_peaks = detect_r_peaks(ecg1, ecg2, fs, already_filtered=prefiltered)
    ppg_filtered = ppg_signal if prefiltered else _bandpass(ppg_signal, fs, 0.5, min(8.0, fs * 0.40))
    ppg_peaks = _detect_ppg_peaks(ppg_filtered, fs)
    vpg = np.gradient(ppg_filtered)
    apg = np.gradient(vpg)
    vpg_peaks = _detect_ppg_peaks(vpg, fs)

    if len(r_peaks) < 4 or len(ppg_peaks) < 3:
        raise ValueError("Not enough reliable ECG or PPG peaks in this window")

    rr_ms = np.diff(r_peaks) * (1000.0 / fs)
    pat_values: list[float] = []
    pat_slope_values: list[float] = []
    for r_index in r_peaks:
        following = ppg_peaks[(ppg_peaks > r_index + int(0.08 * fs)) & (ppg_peaks < r_index + int(0.65 * fs))]
        if len(following):
            pat_values.append(float((following[0] - r_index) * 1000.0 / fs))
        following_vpg = vpg_peaks[(vpg_peaks > r_index + int(0.05 * fs)) & (vpg_peaks < r_index + int(0.50 * fs))]
        if len(following_vpg):
            pat_slope_values.append(float((following_vpg[0] - r_index) * 1000.0 / fs))
    if len(pat_values) < 2:
        raise ValueError("Could not align enough ECG and PPG pulses")

    if len(rr_ms) > 1:
        rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
        sdnn = float(np.std(rr_ms, ddof=1))
    else:
        rmssd = sdnn = 0.0

    return {
        "pat_peak_mean_ms": float(np.mean(pat_values)),
        "pat_peak_std_ms": float(np.std(pat_values)),
        "pat_slope_mean_ms": float(np.mean(pat_slope_values)) if pat_slope_values else float(np.mean(pat_values)),
        "hr_bpm": float(60000.0 / np.median(rr_ms)),
        "rr_mean_ms": float(np.mean(rr_ms)),
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd,
        "ppg_std": float(np.std(ppg_filtered)),
        "ppg_skew": float(np.nan_to_num(skew(ppg_filtered))),
        "vpg_max": float(np.max(vpg)),
        "vpg_min": float(np.min(vpg)),
        "apg_max": float(np.max(apg)),
        "apg_min": float(np.min(apg)),
    }


def _read_bp_triplet(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.genfromtxt(path, delimiter=",")
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("Expected a CSV matrix")
    raw = raw[~np.all(~np.isfinite(raw), axis=1)]
    raw = raw[:, ~np.all(~np.isfinite(raw), axis=0)]
    if raw.shape[0] == 3 and raw.shape[1] > 3:
        ppg, abp, ecg = raw[0], raw[1], raw[2]
    elif raw.shape[1] == 3:
        ppg, abp, ecg = raw[:, 0], raw[:, 1], raw[:, 2]
    else:
        raise ValueError(f"Expected 3 signal rows or columns; got {raw.shape}")
    return _as_signal(ppg, "PPG"), _as_signal(abp, "ABP"), _as_signal(ecg, "ECG")


def _bp_rows_for_signals(
    ppg: np.ndarray, abp: np.ndarray, ecg: np.ndarray, record_id: str, group_id: str, fs: int = MODEL_FS
) -> list[dict[str, Any]]:
    ppg = _as_signal(ppg, "PPG")
    abp = _as_signal(abp, "ABP")
    ecg = _as_signal(ecg, "ECG")
    shortest = min(len(ppg), len(abp), len(ecg))
    ppg, abp, ecg = ppg[:shortest], abp[:shortest], ecg[:shortest]
    window = int(WINDOW_SECONDS * fs)
    # Keep one of every two non-overlapping windows to reduce serially
    # correlated training examples while retaining broad coverage.
    step = 2 * window
    # Filter once per source record instead of repeating costly zero-phase
    # filtering for every overlapping window.
    ecg_detection = _bandpass(ecg, fs, 5.0, min(25.0, fs * 0.40))
    ppg_filtered = _bandpass(ppg, fs, 0.5, min(8.0, fs * 0.40))
    rows: list[dict[str, Any]] = []
    for window_index, start in enumerate(range(0, shortest - window + 1, step)):
        end = start + window
        abp_window = abp[start:end]
        systolic, _ = find_peaks(abp_window, distance=int(0.30 * fs), prominence=10.0)
        diastolic, _ = find_peaks(-abp_window, distance=int(0.30 * fs), prominence=10.0)
        if len(systolic) < 3 or len(diastolic) < 3:
            continue
        sbp = float(np.mean(abp_window[systolic]))
        dbp = float(np.mean(abp_window[diastolic]))
        if not (75 <= sbp <= 220 and 40 <= dbp <= 140 and sbp - dbp >= 10):
            continue
        try:
            features = extract_vital_features(
                ecg_detection[start:end], ppg_filtered[start:end], fs, prefiltered=True
            )
        except ValueError:
            continue
        rows.append({
            **features,
            "record_id": record_id,
            "group_id": group_id,
            "window_index": window_index,
            "SBP": sbp,
            "DBP": dbp,
        })
    return rows


def _bp_rows_for_file(path: Path, fs: int = MODEL_FS) -> list[dict[str, Any]]:
    ppg, abp, ecg = _read_bp_triplet(path)
    return _bp_rows_for_signals(ppg, abp, ecg, path.stem, path.stem, fs)


def _iter_three_channel_records(array: np.ndarray, variable_name: str) -> Iterable[tuple[str, np.ndarray]]:
    """Yield PPG/ABP/ECG arrays from common MATLAB channel/record layouts."""
    values = np.asarray(array)
    values = np.squeeze(values)
    if values.ndim < 2:
        return
    channel_axes = [axis for axis, size in enumerate(values.shape) if size == 3]
    if len(channel_axes) != 1:
        return
    channel_axis = channel_axes[0]
    values = np.moveaxis(values, channel_axis, 0)
    if values.ndim == 2:
        yield variable_name, values
        return
    sample_axis = 1 + int(np.argmax(values.shape[1:]))
    values = np.moveaxis(values, sample_axis, -1)
    record_shape = values.shape[1:-1]
    if not record_shape:
        yield variable_name, values.reshape(3, -1)
        return
    for record_index in np.ndindex(record_shape):
        record = values[(slice(None),) + record_index + (slice(None),)]
        yield f"{variable_name}_{'_'.join(map(str, record_index))}", np.asarray(record)


def _iter_mat_arrays(path: Path) -> Iterable[tuple[str, np.ndarray]]:
    """Read MATLAB v7.3 HDF5 arrays, including referenced arrays when present."""
    try:
        with h5py.File(path, "r") as mat:
            def walk(group: Any, prefix: str = "") -> Iterable[tuple[str, np.ndarray]]:
                for name, obj in group.items():
                    full_name = f"{prefix}/{name}" if prefix else name
                    # MATLAB v7.3 stores cell contents in #refs# and also links
                    # them from the cell array. Read each signal only through
                    # the cell array; walking #refs# would duplicate every record.
                    if name == "#refs#":
                        continue
                    if isinstance(obj, h5py.Group):
                        yield from walk(obj, full_name)
                    elif h5py.check_dtype(ref=obj.dtype) is not None:
                        for index, reference in enumerate(obj[()].reshape(-1)):
                            if reference:
                                referenced = mat[reference]
                                if isinstance(referenced, h5py.Dataset):
                                    yield from _iter_three_channel_records(referenced[()], f"{full_name}_{index}")
                    else:
                        yield from _iter_three_channel_records(obj[()], full_name)

            yield from walk(mat)
    except OSError:
        legacy = loadmat(path)
        for name, value in legacy.items():
            if name.startswith("__"):
                continue
            yield from _iter_three_channel_records(value, name)


def _split_groups(
    frame: pd.DataFrame,
    group_column: str,
    target_column: str | None = None,
    classification: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = frame[group_column].astype(str).to_numpy()
    if len(np.unique(groups)) < 4:
        raise ValueError(f"Need at least 4 independent {group_column} groups for a train/validation/test split")
    y = None if target_column is None else frame[target_column].to_numpy()
    for seed in range(42, 142):
        first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        trainval, test = next(first.split(frame, y, groups))
        second = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 1000)
        train_local, val_local = next(second.split(frame.iloc[trainval], None if y is None else y[trainval], groups[trainval]))
        train = trainval[train_local]
        val = trainval[val_local]
        if not classification:
            return train, val, test
        if all(len(np.unique(y[split])) == 2 for split in (train, val, test)):
            return train, val, test
    raise ValueError("Could not form train, validation, and test groups containing both classes")


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    return {
        "MAE_mmHg": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_mmHg": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias_mmHg": float(np.mean(error)),
        "error_std_mmHg": float(np.std(error)),
        "within_5_mmHg_pct": float(np.mean(np.abs(error) <= 5.0) * 100.0),
        "within_10_mmHg_pct": float(np.mean(np.abs(error) <= 10.0) * 100.0),
        "within_15_mmHg_pct": float(np.mean(np.abs(error) <= 15.0) * 100.0),
    }


def train_bp_model(samples_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Train BP regressors using record-level splits and save held-out metrics."""
    samples_path = Path(samples_dir)
    csv_files = sorted(samples_path.rglob("rec_*.csv"))
    mat_files = sorted(path for path in samples_path.rglob("*.mat") if path.name.lower().startswith("part"))
    files = csv_files + mat_files
    if not files:
        raise FileNotFoundError(f"No rec_*.csv or Part_*.mat files found below {samples_path}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / ".bp_feature_cache_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    LOG.info("Extracting BP windows from %d source files", len(files))
    for file_index, path in enumerate(files, start=1):
        LOG.info("Reading BP source %d/%d: %s", file_index, len(files), path.name)
        cache_path = cache_dir / f"{file_index:02d}_{path.stem}.joblib"
        if cache_path.exists():
            cached = joblib.load(cache_path)
            if cached.get("version") == 2 and cached.get("source") == str(path.resolve()):
                file_rows = cached["rows"]
                rows.extend(file_rows)
                LOG.info("Loaded %d cached BP windows for %s", len(file_rows), path.name)
                continue

        file_rows: list[dict[str, Any]] = []
        try:
            if path.suffix.lower() == ".csv":
                file_rows = _bp_rows_for_file(path)
            else:
                found_records = 0
                for variable_name, matrix in _iter_mat_arrays(path):
                    values = np.asarray(matrix, dtype=np.float64)
                    if values.ndim != 2:
                        continue
                    if values.shape[0] == 3 and values.shape[1] > 3:
                        ppg, abp, ecg = values[0], values[1], values[2]
                    elif values.shape[1] == 3 and values.shape[0] > 3:
                        ppg, abp, ecg = values[:, 0], values[:, 1], values[:, 2]
                    else:
                        continue
                    found_records += 1
                    try:
                        file_rows.extend(_bp_rows_for_signals(
                            _as_signal(ppg, "PPG"),
                            _as_signal(abp, "ABP"),
                            _as_signal(ecg, "ECG"),
                            f"{path.stem}:{variable_name}",
                            path.stem,
                        ))
                    except Exception as exc:
                        skipped.append(f"{path.name}/{variable_name}: {exc}")
                    if found_records % 500 == 0:
                        LOG.info("%s: processed %d source signals", path.name, found_records)
                if found_records == 0:
                    skipped.append(f"{path.name}: no three-channel signal arrays found")
                else:
                    LOG.info(
                        "%s: extracted %d BP windows from %d source signals",
                        path.name,
                        len(file_rows),
                        found_records,
                    )
        except Exception as exc:
            skipped.append(f"{path.name}: {exc}")
            file_rows = []
        joblib.dump(
            {"version": 2, "source": str(path.resolve()), "rows": file_rows},
            cache_path,
            compress=1,
        )
        rows.extend(file_rows)
        LOG.info("Saved %d BP feature windows for %s", len(file_rows), path.name)
    frame = pd.DataFrame(rows)
    if len(frame) < 100:
        raise ValueError(f"Only {len(frame)} usable BP windows were extracted; check the dataset layout and signal format")

    train_idx, val_idx, test_idx = _split_groups(frame, "group_id")
    x_train = frame.iloc[train_idx][BP_FEATURES]
    x_val = frame.iloc[val_idx][BP_FEATURES]
    x_test = frame.iloc[test_idx][BP_FEATURES]
    candidate_factories = {
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=42
        ),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=42
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42
        ),
    }
    models: dict[str, Any] = {}
    selected: dict[str, str] = {}
    metrics: dict[str, Any] = {
        "split_unit": "source file (the public dataset does not provide reliable subject identifiers)",
        "record_counts": {
            "train": int(frame.iloc[train_idx].group_id.nunique()),
            "validation": int(frame.iloc[val_idx].group_id.nunique()),
            "test": int(frame.iloc[test_idx].group_id.nunique()),
        },
        "window_counts": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "source_groups": {
            "train": sorted(frame.iloc[train_idx].group_id.astype(str).unique().tolist()),
            "validation": sorted(frame.iloc[val_idx].group_id.astype(str).unique().tolist()),
            "test": sorted(frame.iloc[test_idx].group_id.astype(str).unique().tolist()),
        },
        "skipped_files": skipped,
        "targets": {},
    }

    test_frame = frame.iloc[test_idx].copy()
    for target in ("SBP", "DBP"):
        y_train = frame.iloc[train_idx][target].to_numpy()
        y_val = frame.iloc[val_idx][target].to_numpy()
        y_test = frame.iloc[test_idx][target].to_numpy()
        best_name, best_model, best_mae = "", None, float("inf")
        for name, make_candidate in candidate_factories.items():
            candidate = make_candidate()
            candidate.fit(x_train, y_train)
            val_pred = candidate.predict(x_val)
            val_mae = float(mean_absolute_error(y_val, val_pred))
            if val_mae < best_mae:
                best_name, best_model, best_mae = name, candidate, val_mae
        assert best_model is not None
        models[target] = best_model
        selected[target] = best_name
        test_pred = best_model.predict(x_test)
        target_metrics: dict[str, Any] = {
            "selected_model": best_name,
            "validation_MAE_mmHg": best_mae,
            "uncalibrated_test": _regression_metrics(y_test, test_pred),
        }

        calibrated_true: list[float] = []
        calibrated_pred: list[float] = []
        test_frame[f"pred_{target}"] = test_pred
        for _, record in test_frame.sort_values("window_index").groupby("record_id"):
            if len(record) < 2:
                continue
            first = record.iloc[0]
            offset = float(first[target] - first[f"pred_{target}"])
            calibrated_true.extend(record.iloc[1:][target].astype(float).tolist())
            calibrated_pred.extend((record.iloc[1:][f"pred_{target}"] + offset).astype(float).tolist())
        if calibrated_true:
            target_metrics["one_reference_calibration_test"] = _regression_metrics(
                np.asarray(calibrated_true), np.asarray(calibrated_pred)
            )
            target_metrics["calibration_note"] = (
                "The first held-out window is used as a simulated cuff reference and is excluded from scoring. "
                "This metric only applies when a real reference reading is supplied on the device."
            )
        metrics["targets"][target] = target_metrics

    bundle = {
        "models": models,
        "features": BP_FEATURES,
        "fs": MODEL_FS,
        "window_seconds": WINDOW_SECONDS,
        "selected_models": selected,
        "evaluation": metrics,
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "bp_model.joblib")
    _write_json(out / "bp_evaluation.json", metrics)
    LOG.info("BP evaluation saved to %s", out / "bp_evaluation.json")
    return metrics


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _select_two_ecg_columns(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, str]]:
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    candidates: list[tuple[str, np.ndarray]] = []
    for column in frame.columns:
        lower = column.lower().replace(" ", "")
        if any(token in lower for token in ("sample", "time", "index", "unnamed", "record")):
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(values).mean() >= 0.90:
            candidates.append((column, values))
    if len(candidates) < 2:
        raise ValueError("Expected two numeric ECG lead columns")
    preferred = next((i for i, item in enumerate(candidates) if item[0].lower().replace(" ", "") in {"mlii", "ml2", "lead2"}), None)
    if preferred is not None and preferred != 0:
        candidates.insert(0, candidates.pop(preferred))
    name1, signal1 = candidates[0]
    name2, signal2 = candidates[1]
    length = min(len(signal1), len(signal2))
    return _as_signal(signal1[:length], f"{name1}"), _as_signal(signal2[:length], f"{name2}"), (name1, name2)


def _read_annotations(path: Path) -> tuple[np.ndarray, list[str]]:
    samples: list[int] = []
    symbols: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 3 and parts[1].isdigit():
                samples.append(int(parts[1]))
                symbols.append(parts[2])
    if not samples:
        raise ValueError(f"No beat annotations parsed from {path.name}")
    order = np.argsort(samples)
    return np.asarray(samples, dtype=int)[order], [symbols[index] for index in order]


def _lead_features(normalized: np.ndarray, beat_index: int, fs: int, prefix: str) -> tuple[dict[str, float], np.ndarray]:
    pre, post = int(0.25 * fs), int(0.40 * fs)
    if beat_index - pre < 0 or beat_index + post >= len(normalized):
        raise ValueError("Beat is too close to a window edge")
    beat = normalized[beat_index - pre:beat_index + post]
    qrs = normalized[beat_index - int(0.06 * fs):beat_index + int(0.06 * fs)]
    st = normalized[beat_index + int(0.08 * fs):beat_index + int(0.28 * fs)]
    wave = np.interp(np.linspace(0, len(beat) - 1, 40), np.arange(len(beat)), beat)
    features = {
        f"{prefix}_r_amp": float(normalized[beat_index]),
        f"{prefix}_qrs_ptp": float(np.ptp(qrs)),
        f"{prefix}_qrs_energy": float(np.mean(qrs**2)),
        f"{prefix}_st_mean": float(np.mean(st)),
        f"{prefix}_st_std": float(np.std(st)),
        f"{prefix}_beat_skew": float(np.nan_to_num(skew(beat))),
        f"{prefix}_beat_kurtosis": float(np.nan_to_num(kurtosis(beat))),
    }
    for index, value in enumerate(wave):
        features[f"{prefix}_wave_{index:02d}"] = float(value)
    return features, wave


def _ecg_window_rows(
    ecg1: np.ndarray,
    ecg2: np.ndarray,
    positions: np.ndarray,
    fs: int,
    symbols: list[str] | None = None,
) -> list[dict[str, Any]]:
    filtered1 = _bandpass(ecg1, fs, 0.5, min(40.0, fs * 0.45))
    filtered2 = _bandpass(ecg2, fs, 0.5, min(40.0, fs * 0.45))
    norm1, norm2 = _robust_normalize(filtered1), _robust_normalize(filtered2)
    rows: list[dict[str, Any]] = []
    pre, post = int(0.25 * fs), int(0.40 * fs)
    for beat_number in range(1, len(positions) - 1):
        beat_index = int(positions[beat_number])
        if beat_index - pre < 0 or beat_index + post >= len(norm1):
            continue
        previous_rr = float((positions[beat_number] - positions[beat_number - 1]) * 1000.0 / fs)
        next_rr = float((positions[beat_number + 1] - positions[beat_number]) * 1000.0 / fs)
        lead1, wave1 = _lead_features(norm1, beat_index, fs, "lead1")
        lead2, wave2 = _lead_features(norm2, beat_index, fs, "lead2")
        corr = float(np.corrcoef(wave1, wave2)[0, 1]) if np.std(wave1) > 1e-8 and np.std(wave2) > 1e-8 else 0.0
        features: dict[str, Any] = {
            "beat_position": beat_index,
            "rr_previous_ms": previous_rr,
            "rr_next_ms": next_rr,
            "rr_ratio": float(previous_rr / (next_rr + 1e-6)),
            "rr_delta_ms": float(next_rr - previous_rr),
            "lead_cross_correlation": float(np.nan_to_num(corr)),
            "lead_qrs_energy_ratio": float(lead1["lead1_qrs_energy"] / (lead2["lead2_qrs_energy"] + 1e-6)),
            **lead1,
            **lead2,
        }
        if symbols is not None:
            symbol = symbols[beat_number]
            if symbol in NORMAL_BEATS:
                features["target"] = 0
            elif symbol in ABNORMAL_BEATS:
                features["target"] = 1
            else:
                continue
        rows.append(features)
    return rows


def _record_subject(record_id: str) -> str:
    # PhysioNet documents records 201 and 202 as recordings from the same person.
    return "subject_201_202" if record_id in {"201", "202"} else f"subject_{record_id}"


def _ecg_rows_from_arrays(
    record_id: str,
    ecg1_source: np.ndarray,
    ecg2_source: np.ndarray,
    source_fs: int,
    samples_source: np.ndarray,
    symbols: list[str],
    lead_names: tuple[str, str],
) -> tuple[list[dict[str, Any]], tuple[str, str]]:
    ecg1 = _resample(_as_signal(ecg1_source, "ECG channel 1"), source_fs, MODEL_FS)
    ecg2 = _resample(_as_signal(ecg2_source, "ECG channel 2"), source_fs, MODEL_FS)
    valid = [symbol in NORMAL_BEATS or symbol in ABNORMAL_BEATS for symbol in symbols]
    samples_source = np.asarray(samples_source, dtype=int)[valid]
    symbols = [symbol for symbol, keep in zip(symbols, valid) if keep]
    samples = np.rint(samples_source * MODEL_FS / source_fs).astype(int)
    window = WINDOW_SAMPLES
    rows: list[dict[str, Any]] = []
    for window_id, start in enumerate(range(0, min(len(ecg1), len(ecg2)) - window + 1, window)):
        end = start + window
        in_window = (samples >= start) & (samples < end)
        local_samples = samples[in_window] - start
        local_symbols = [symbol for symbol, keep in zip(symbols, in_window) if keep]
        if len(local_samples) < 3:
            continue
        try:
            window_rows = _ecg_window_rows(
                ecg1[start:end], ecg2[start:end], local_samples, MODEL_FS, local_symbols
            )
        except ValueError:
            continue
        for row in window_rows:
            row.update({
                "record_id": record_id,
                "subject_id": _record_subject(record_id),
                "window_id": f"{record_id}:{window_id}",
            })
            rows.append(row)
    return rows, lead_names


def _ecg_rows_for_record(signal_path: Path, annotation_path: Path) -> tuple[list[dict[str, Any]], tuple[str, str]]:
    ecg1, ecg2, samples, symbols, source_fs, lead_names = _load_ecg_csv_record(signal_path, annotation_path)
    return _ecg_rows_from_arrays(signal_path.stem, ecg1, ecg2, source_fs, samples, symbols, lead_names)


def _load_ecg_csv_record(
    signal_path: Path, annotation_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], int, tuple[str, str]]:
    ecg1, ecg2, lead_names = _select_two_ecg_columns(signal_path)
    samples, symbols = _read_annotations(annotation_path)
    return ecg1, ecg2, samples, symbols, 360, lead_names


def _ecg_rows_for_wfdb(record_path: Path) -> tuple[list[dict[str, Any]], tuple[str, str]]:
    ecg1, ecg2, samples, symbols, source_fs, lead_names = _load_ecg_wfdb_record(record_path)
    return _ecg_rows_from_arrays(record_path.name, ecg1, ecg2, source_fs, samples, symbols, lead_names)


def _load_ecg_wfdb_record(
    record_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], int, tuple[str, str]]:
    try:
        import wfdb
    except ImportError as exc:
        raise ImportError("Install wfdb to read PhysioNet WFDB records: pip install wfdb") from exc
    record = wfdb.rdrecord(str(record_path))
    annotations = wfdb.rdann(str(record_path), "atr")
    if record.p_signal is None or record.p_signal.shape[1] < 2:
        raise ValueError("Expected two ECG channels in WFDB record")
    names = list(record.sig_name)
    primary = next((i for i, name in enumerate(names) if name.upper().replace(" ", "") in {"MLII", "ML2"}), 0)
    secondary = next(i for i in range(len(names)) if i != primary)
    lead_names = (names[primary], names[secondary])
    symbols = list(annotations.symbol)
    return (
        record.p_signal[:, primary],
        record.p_signal[:, secondary],
        np.asarray(annotations.sample, dtype=int),
        symbols,
        int(record.fs),
        lead_names,
    )


def _window_targets_and_risk(
    labels: np.ndarray, probabilities: np.ndarray, window_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"label": labels, "probability": probabilities, "window_id": window_ids})
    grouped = frame.groupby("window_id", sort=False).agg(label=("label", "max"), risk=("probability", "max"))
    return grouped.index.to_numpy(), grouped["label"].to_numpy(dtype=int), grouped["risk"].to_numpy(dtype=float)


def _threshold_for_f2(
    labels: np.ndarray,
    probabilities: np.ndarray,
    min_specificity: float = 0.80,
) -> float:
    candidates = np.unique(np.quantile(probabilities, np.linspace(0.01, 0.99, 99)))
    candidates = np.unique(np.concatenate(([0.01], candidates, [0.99])))
    scored: list[tuple[float, float, float]] = []
    specificity_constrained: list[tuple[float, float, float]] = []
    for threshold in candidates:
        predictions = probabilities >= threshold
        score = fbeta_score(labels, predictions, beta=2, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
        specificity = tn / (tn + fp) if tn + fp else 0.0
        item = (float(score), float(recall), float(threshold))
        scored.append(item)
        if specificity >= min_specificity:
            specificity_constrained.append(item)
    # Prefer the most sensitive F2 choice that meets the validation
    # false-positive constraint; fall back only if validation has no negatives.
    return max(specificity_constrained or scored)[2]


def _threshold_for_accuracy(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Select the validation threshold with highest accuracy; test remains untouched."""
    candidates = np.unique(np.concatenate(([0.01], np.quantile(probabilities, np.linspace(0.01, 0.99, 99)), [0.99])))
    scored: list[tuple[float, float, float, float]] = []
    for threshold in candidates:
        predictions = probabilities >= threshold
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        tn, fp, fn, tp = (int(value) for value in matrix.ravel())
        accuracy = (tn + tp) / max(1, tn + fp + fn + tp)
        recall = tp / max(1, tp + fn)
        f2 = fbeta_score(labels, predictions, beta=2, zero_division=0)
        scored.append((float(accuracy), float(f2), float(recall), float(threshold)))
    return max(scored)[3]


def _classification_metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (int(value) for value in matrix.ravel())
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else None
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_abnormal": float(precision_score(labels, predictions, zero_division=0)),
        "recall_abnormal": float(recall_score(labels, predictions, zero_division=0)),
        "f1_abnormal": float(f1_score(labels, predictions, zero_division=0)),
        "f2_abnormal": float(fbeta_score(labels, predictions, beta=2, zero_division=0)),
        "specificity_normal": None if specificity is None else float(specificity),
        "balanced_accuracy": None if specificity is None else float((specificity + recall_score(labels, predictions, zero_division=0)) / 2.0),
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "TP": true_positive,
    }
    if len(np.unique(labels)) == 2:
        result["ROC_AUC"] = float(roc_auc_score(labels, probabilities))
        result["PR_AUC_average_precision"] = float(average_precision_score(labels, probabilities))
    else:
        result["ROC_AUC"] = result["PR_AUC_average_precision"] = None
    return result


def _aggregate_ecg_feature_rows(rows: list[dict[str, Any]], features: list[str]) -> dict[str, float]:
    """Summarize detected beat features into one fixed-width window vector."""
    result: dict[str, float] = {"beat_count": float(len(rows))}
    for feature in features:
        values = np.asarray([row.get(feature, 0.0) for row in rows], dtype=float)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if values.size:
            result[f"{feature}__mean"] = float(np.mean(values))
            result[f"{feature}__std"] = float(np.std(values))
            result[f"{feature}__min"] = float(np.min(values))
            result[f"{feature}__max"] = float(np.max(values))
        else:
            result[f"{feature}__mean"] = 0.0
            result[f"{feature}__std"] = 0.0
            result[f"{feature}__min"] = 0.0
            result[f"{feature}__max"] = 0.0
    return result


def _aggregate_annotated_windows(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Build training windows from expert-marked beats, without using labels as features."""
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    for _, group in frame.groupby("window_id", sort=False):
        rows.append(_aggregate_ecg_feature_rows(group.to_dict(orient="records"), features))
        labels.append(int(group["target"].max()))
    return pd.DataFrame(rows), np.asarray(labels, dtype=int)


def _end_to_end_ecg_evaluation(
    record_sources: dict[str, tuple[str, Path, Path | None]],
    test_record_ids: Iterable[str],
    model: Any,
    features: list[str],
    threshold: float,
) -> dict[str, Any]:
    """Evaluate automatic QRS detection and arrhythmia prediction together."""
    beat_labels: list[int] = []
    beat_probabilities: list[float] = []
    beat_window_ids: list[str] = []
    annotation_count = detection_matches = detection_count = 0
    tolerance = int(0.10 * MODEL_FS)
    window_labels: list[int] = []
    window_risks: list[float] = []
    window_feature_rows: list[dict[str, float]] = []

    record_ids = list(test_record_ids)
    for record_number, record_id in enumerate(record_ids, start=1):
        source_type, source_path, annotation_path = record_sources[record_id]
        if source_type == "csv":
            assert annotation_path is not None
            ecg1_src, ecg2_src, samples_src, symbols, source_fs, _ = _load_ecg_csv_record(source_path, annotation_path)
        else:
            ecg1_src, ecg2_src, samples_src, symbols, source_fs, _ = _load_ecg_wfdb_record(source_path)
        valid = [symbol in NORMAL_BEATS or symbol in ABNORMAL_BEATS for symbol in symbols]
        samples_src = np.asarray(samples_src, dtype=int)[valid]
        symbols = [symbol for symbol, keep in zip(symbols, valid) if keep]
        ecg1 = _resample(_as_signal(ecg1_src, "ECG channel 1"), source_fs, MODEL_FS)
        ecg2 = _resample(_as_signal(ecg2_src, "ECG channel 2"), source_fs, MODEL_FS)
        samples = np.rint(samples_src * MODEL_FS / source_fs).astype(int)

        record_windows: list[tuple[int, list[tuple[int, int]], list[dict[str, Any]]]] = []
        batch_scored_rows: list[dict[str, Any]] = []
        for window_index, start in enumerate(range(0, min(len(ecg1), len(ecg2)) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)):
            end = start + WINDOW_SAMPLES
            in_window = (samples >= start) & (samples < end)
            local_samples = samples[in_window] - start
            local_symbols = [symbol for symbol, keep in zip(symbols, in_window) if keep]
            if len(local_samples) < 3:
                continue
            det_peaks = detect_r_peaks_xqrs(ecg1[start:end], ecg2[start:end], MODEL_FS)
            detection_count += len(det_peaks)

            # Match detections one-to-one with all annotated beats to score QRS detection.
            used_for_detection: set[int] = set()
            for reference_position in local_samples:
                annotation_count += 1
                if len(det_peaks):
                    distances = np.abs(det_peaks - int(reference_position))
                    candidates = np.argsort(distances)
                    match = next((int(idx) for idx in candidates if int(idx) not in used_for_detection and distances[idx] <= tolerance), None)
                    if match is not None:
                        used_for_detection.add(match)
                        detection_matches += 1

            relevant_rows: list[tuple[int, int]] = []
            for position, symbol in zip(local_samples, local_symbols):
                if symbol in NORMAL_BEATS:
                    relevant_rows.append((int(position), 0))
                elif symbol in ABNORMAL_BEATS:
                    relevant_rows.append((int(position), 1))
            if not relevant_rows:
                continue
            # Collect this record's rows and predict them in one batch. This
            # avoids thousands of tiny parallel predict_proba calls.
            scored_rows = _ecg_window_rows(ecg1[start:end], ecg2[start:end], det_peaks, MODEL_FS)
            record_windows.append((window_index, relevant_rows, scored_rows))
            batch_scored_rows.extend(scored_rows)

        batch_probabilities = (
            model.predict_proba(pd.DataFrame(batch_scored_rows)[features])[:, 1].astype(float)
            if batch_scored_rows else np.empty(0, dtype=float)
        )
        probability_offset = 0
        for window_index, relevant_rows, scored_rows in record_windows:
            row_count = len(scored_rows)
            scored_probabilities = batch_probabilities[probability_offset:probability_offset + row_count]
            probability_offset += row_count
            scored_positions = [int(row["beat_position"]) for row in scored_rows]
            window_positive = int(any(label == 1 for _, label in relevant_rows))
            scored_used: set[int] = set()
            window_probabilities: list[float] = []
            for reference_position, label in relevant_rows:
                beat_labels.append(label)
                beat_window_ids.append(f"{record_id}:{window_index}")
                probability = 0.0
                if scored_positions:
                    distances = np.abs(np.asarray(scored_positions) - reference_position)
                    candidates = np.argsort(distances)
                    match = next((int(idx) for idx in candidates if int(idx) not in scored_used and distances[idx] <= tolerance), None)
                    if match is not None:
                        scored_used.add(match)
                        probability = scored_probabilities[match]
                beat_probabilities.append(float(probability))
                window_probabilities.append(float(probability))

            # An unannotated QRS detection classified as abnormal is a false alert.
            for index, probability in enumerate(scored_probabilities):
                if index not in scored_used:
                    beat_labels.append(0)
                    beat_probabilities.append(float(probability))
                    beat_window_ids.append(f"{record_id}:{window_index}")
                    window_probabilities.append(float(probability))
            window_labels.append(window_positive)
            window_risks.append(max(window_probabilities, default=0.0))
            window_feature_rows.append(_aggregate_ecg_feature_rows(scored_rows, features))
        LOG.info("End-to-end evaluation processed %d/%d records: %s", record_number, len(record_ids), record_id)

    if not beat_labels or not window_labels:
        raise ValueError("No labeled test beats could be matched for end-to-end evaluation")
    labels = np.asarray(beat_labels, dtype=int)
    probabilities = np.asarray(beat_probabilities, dtype=float)
    predictions = probabilities >= threshold
    window_y = np.asarray(window_labels, dtype=int)
    window_p = np.asarray(window_risks, dtype=float)
    window_pred = window_p >= threshold
    return {
        "qrs_detection": {
            "reference_beats": int(annotation_count),
            "detected_beats": int(detection_count),
            "matched_beats_within_100ms": int(detection_matches),
            "sensitivity": float(detection_matches / annotation_count) if annotation_count else None,
            "positive_predictivity": float(detection_matches / detection_count) if detection_count else None,
        },
        "beat_metrics_including_missed_qrs": _classification_metrics(labels, predictions, probabilities),
        "window_metrics_including_missed_qrs": _classification_metrics(window_y, window_pred, window_p),
        "note": "End-to-end score runs WFDB XQRS on both leads, merges peaks within 80 ms, matches annotations within 100 ms, and assigns missed annotated beats zero abnormal probability.",
        "_window_labels": window_y.tolist(),
        "_window_risks": window_p.tolist(),
        "_window_feature_rows": window_feature_rows,
        "_beat_labels": labels.tolist(),
        "_beat_probabilities": probabilities.tolist(),
    }


def train_arrhythmia_model(
    mitdb_dir: str | Path,
    output_dir: str | Path,
    reuse_existing_model: bool = False,
) -> dict[str, Any]:
    """Train a dual-lead beat model with subject-separated evaluation."""
    root = Path(mitdb_dir)
    annotation_paths = sorted(root.rglob("*annotations.txt"))
    signal_paths = {path.stem: path for path in root.rglob("*.csv") if path.stem.isdigit()}
    wfdb_headers = sorted(root.rglob("*.hea"))
    if not ((annotation_paths and signal_paths) or wfdb_headers):
        raise FileNotFoundError(f"Expected MIT-BIH CSV+annotation files or WFDB .hea/.dat/.atr files below {root}")
    annotation_by_record: dict[str, Path] = {}
    for path in annotation_paths:
        match = re.match(r"(\d+)", path.name)
        if match:
            annotation_by_record[match.group(1)] = path
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    lead_layouts: dict[str, list[str]] = {}
    record_sources: dict[str, tuple[str, Path, Path | None]] = {}
    total_records = len(signal_paths) if signal_paths else len(wfdb_headers)
    LOG.info("Extracting dual-lead ECG beats from %d records", total_records)
    if signal_paths:
        for record_index, (record_id, signal_path) in enumerate(sorted(signal_paths.items()), start=1):
            if record_id not in annotation_by_record:
                continue
            try:
                record_rows, lead_names = _ecg_rows_for_record(signal_path, annotation_by_record[record_id])
                rows.extend(record_rows)
                lead_layouts[record_id] = list(lead_names)
                record_sources[record_id] = ("csv", signal_path, annotation_by_record[record_id])
            except Exception as exc:
                skipped.append(f"{record_id}: {exc}")
            LOG.info("Processed ECG record %d/%d: %s", record_index, total_records, record_id)
    else:
        numeric_headers = [path for path in wfdb_headers if path.stem.isdigit()]
        header_by_record = {path.stem: path for path in numeric_headers}
        batch_size = 4
        for batch_start in range(0, len(numeric_headers), batch_size):
            batch = numeric_headers[batch_start : batch_start + batch_size]

            def extract_header(header_path: Path) -> tuple[str, list[dict[str, Any]], tuple[str, str] | None, str | None]:
                record_id = header_path.stem
                try:
                    record_rows, lead_names = _ecg_rows_for_wfdb(header_path.with_suffix(""))
                    return record_id, record_rows, lead_names, None
                except Exception as exc:
                    return record_id, [], None, str(exc)

            batch_results = joblib.Parallel(n_jobs=batch_size, prefer="threads")(
                joblib.delayed(extract_header)(header_path) for header_path in batch
            )
            for record_id, record_rows, lead_names, error in batch_results:
                if error is not None:
                    skipped.append(f"{record_id}: {error}")
                else:
                    rows.extend(record_rows)
                    assert lead_names is not None
                    lead_layouts[record_id] = list(lead_names)
                    record_sources[record_id] = ("wfdb", header_by_record[record_id].with_suffix(""), None)
                LOG.info("Processed ECG record %d/%d: %s", len(record_sources) + len(skipped), total_records, record_id)
    frame = pd.DataFrame(rows)
    if frame.empty or frame["target"].nunique() < 2:
        raise ValueError("No usable two-lead normal/abnormal beat examples were extracted")
    metadata = {"record_id", "subject_id", "window_id", "beat_position", "target"}
    features = [column for column in frame.columns if column not in metadata]
    train_idx, val_idx, test_idx = _split_groups(frame, "subject_id", "target", classification=True)
    out = Path(output_dir)
    model_path = out / "arrhythmia_model_2lead.joblib"
    model_selection_metrics: list[dict[str, Any]] = []
    if reuse_existing_model and model_path.exists():
        existing_bundle = joblib.load(model_path)
        if existing_bundle.get("model_family") != "lightgbm.LGBMClassifier":
            raise ValueError("The saved ECG model is not LightGBM; retrain without --reuse-existing-model")
        model = existing_bundle["model"]
        if existing_bundle.get("features") != features:
            raise ValueError("Existing arrhythmia model features do not match the extracted dataset")
        model_selection_metrics = existing_bundle.get("model_selection", [])
        LOG.info("Reusing existing arrhythmia model; recomputing subject-separated evaluation")
    else:
        x_train = frame.iloc[train_idx][features]
        y_train = frame.iloc[train_idx]["target"].to_numpy(dtype=int)
        x_val = frame.iloc[val_idx][features]
        y_val = frame.iloc[val_idx]["target"].to_numpy(dtype=int)
        candidate_specs = [
            {"name": "compact", "num_leaves": 15, "max_depth": -1, "min_child_samples": 30, "reg_lambda": 1.0},
            {"name": "balanced", "num_leaves": 31, "max_depth": -1, "min_child_samples": 50, "reg_lambda": 2.0},
            {"name": "deep", "num_leaves": 63, "max_depth": 9, "min_child_samples": 80, "reg_lambda": 4.0},
            {
                "name": "original_notebook_two_lead_retrain",
                "num_leaves": 63,
                "max_depth": 8,
                "n_estimators": 700,
                "learning_rate": 0.03,
                "early_stopping_rounds": 50,
                "subsample_freq": 0,
            },
        ]
        best_validation_ap = -1.0
        model = None
        LOG.info("Comparing LightGBM configurations on %d subject-separated validation beats", len(val_idx))
        for spec in candidate_specs:
            name = str(spec["name"])
            params = {key: value for key, value in spec.items() if key != "name"}
            n_estimators = int(params.pop("n_estimators", 1200))
            learning_rate = float(params.pop("learning_rate", 0.025))
            early_stopping_rounds = int(params.pop("early_stopping_rounds", 60))
            reported_params = {
                **params,
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "early_stopping_rounds": early_stopping_rounds,
            }
            candidate = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                objective="binary",
                class_weight="balanced",
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=int(params.pop("subsample_freq", 1)),
                n_jobs=-1,
                random_state=42,
                verbosity=-1,
                **params,
            )
            candidate.fit(
                x_train,
                y_train,
                eval_set=[(x_val, y_val)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            candidate_val_prob = candidate.predict_proba(x_val)[:, 1]
            validation_ap = float(average_precision_score(y_val, candidate_val_prob))
            candidate_result = {
                "name": name,
                "parameters": reported_params,
                "best_iteration": int(candidate.best_iteration_ or candidate.n_estimators),
                "validation_PR_AUC_average_precision": validation_ap,
                "validation_ROC_AUC": float(roc_auc_score(y_val, candidate_val_prob)),
            }
            model_selection_metrics.append(candidate_result)
            LOG.info("LightGBM %s validation PR-AUC: %.4f", name, validation_ap)
            if validation_ap > best_validation_ap:
                best_validation_ap = validation_ap
                model = candidate
        if model is None:
            raise RuntimeError("No LightGBM candidate was trained")
        LOG.info("Selected LightGBM configuration by validation PR-AUC: %s", model_selection_metrics[int(np.argmax([item["validation_PR_AUC_average_precision"] for item in model_selection_metrics]))]["name"])
    val_probabilities = model.predict_proba(frame.iloc[val_idx][features])[:, 1]
    _, val_annotation_window_labels, val_annotation_window_risk = _window_targets_and_risk(
        frame.iloc[val_idx]["target"].to_numpy(),
        val_probabilities,
        frame.iloc[val_idx]["window_id"].to_numpy(),
    )
    val_beat_labels_direct = frame.iloc[val_idx]["target"].to_numpy(dtype=int)
    beat_decision_threshold = _threshold_for_f2(
        val_beat_labels_direct, val_probabilities, min_specificity=0.80
    )
    beat_screening_threshold = _threshold_for_f2(
        val_beat_labels_direct, val_probabilities, min_specificity=0.0
    )
    beat_accuracy_threshold = _threshold_for_accuracy(val_beat_labels_direct, val_probabilities)
    annotated_window_decision_threshold = _threshold_for_f2(
        val_annotation_window_labels, val_annotation_window_risk, min_specificity=0.80
    )
    annotated_window_screening_threshold = _threshold_for_f2(
        val_annotation_window_labels, val_annotation_window_risk, min_specificity=0.0
    )
    annotated_window_accuracy_threshold = _threshold_for_accuracy(
        val_annotation_window_labels, val_annotation_window_risk
    )
    train_window_features, train_window_labels = _aggregate_annotated_windows(
        frame.iloc[train_idx], features
    )

    val_record_ids = frame.iloc[val_idx]["record_id"].unique()
    val_end_to_end = _end_to_end_ecg_evaluation(record_sources, val_record_ids, model, features, 0.5)
    val_window_labels = np.asarray(val_end_to_end.pop("_window_labels"), dtype=int)
    val_window_risk = np.asarray(val_end_to_end.pop("_window_risks"), dtype=float)
    val_window_feature_rows = val_end_to_end.pop("_window_feature_rows")
    val_window_features = pd.DataFrame(val_window_feature_rows)
    val_beat_labels = np.asarray(val_end_to_end.pop("_beat_labels"), dtype=int)
    val_beat_probabilities = np.asarray(val_end_to_end.pop("_beat_probabilities"), dtype=float)
    window_model_selection_metrics: list[dict[str, Any]] = []
    if reuse_existing_model and model_path.exists() and "window_model" in existing_bundle:
        window_model = existing_bundle["window_model"]
        window_model_features = list(existing_bundle["window_model_features"])
        window_model_selection_metrics = existing_bundle.get("window_model_selection", [])
        train_window_risk = window_model.predict_proba(train_window_features[window_model_features])[:, 1]
        val_window_model_risk = window_model.predict_proba(val_window_features[window_model_features])[:, 1]
    else:
        window_model_features = list(train_window_features.columns)
        x_window_train = train_window_features[window_model_features]
        x_window_val = val_window_features[window_model_features]
        window_candidate_specs = [
            {"name": "compact", "num_leaves": 7, "max_depth": -1, "min_child_samples": 20, "reg_lambda": 1.0},
            {"name": "balanced", "num_leaves": 15, "max_depth": -1, "min_child_samples": 30, "reg_lambda": 2.0},
            {"name": "regularized", "num_leaves": 31, "max_depth": 8, "min_child_samples": 50, "reg_lambda": 4.0},
        ]
        best_window_ap = -1.0
        window_model = None
        LOG.info("Training window-level LightGBM on %d expert-annotated train windows", len(train_window_labels))
        for spec in window_candidate_specs:
            name = str(spec["name"])
            params = {key: value for key, value in spec.items() if key != "name"}
            candidate = lgb.LGBMClassifier(
                n_estimators=1000,
                learning_rate=0.025,
                objective="binary",
                class_weight="balanced",
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                n_jobs=-1,
                random_state=42,
                verbosity=-1,
                **params,
            )
            candidate.fit(
                x_window_train,
                train_window_labels,
                eval_set=[(x_window_val, val_window_labels)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            candidate_window_val_risk = candidate.predict_proba(x_window_val)[:, 1]
            validation_ap = float(average_precision_score(val_window_labels, candidate_window_val_risk))
            candidate_result = {
                "name": name,
                "parameters": params,
                "best_iteration": int(candidate.best_iteration_ or candidate.n_estimators),
                "validation_PR_AUC_average_precision": validation_ap,
                "validation_ROC_AUC": float(roc_auc_score(val_window_labels, candidate_window_val_risk)),
            }
            window_model_selection_metrics.append(candidate_result)
            LOG.info("Window LightGBM %s validation PR-AUC: %.4f", name, validation_ap)
            if validation_ap > best_window_ap:
                best_window_ap = validation_ap
                window_model = candidate
        if window_model is None:
            raise RuntimeError("No window-level LightGBM candidate was trained")
        train_window_risk = window_model.predict_proba(x_window_train)[:, 1]
        val_window_model_risk = window_model.predict_proba(x_window_val)[:, 1]
        LOG.info("Selected window-level LightGBM by validation PR-AUC")

    beat_aggregation_validation_ap = float(average_precision_score(val_window_labels, val_window_risk))
    window_model_validation_ap = float(average_precision_score(val_window_labels, val_window_model_risk))
    use_window_model = window_model_validation_ap > beat_aggregation_validation_ap
    primary_window_strategy = "window_lightgbm" if use_window_model else "max_beat_probability"
    val_primary_window_risk = val_window_model_risk if use_window_model else val_window_risk
    LOG.info(
        "Validation window PR-AUC: beat aggregation=%.4f, window LightGBM=%.4f; selected %s",
        beat_aggregation_validation_ap,
        window_model_validation_ap,
        primary_window_strategy,
    )
    # Keep the window model only if it beats max-beat aggregation on validation.
    val_end_to_end["beat_model_max_score_metrics"] = _classification_metrics(
        val_window_labels, val_window_risk >= 0.5, val_window_risk
    )
    val_end_to_end["beat_metrics_including_missed_qrs"] = _classification_metrics(
        val_beat_labels, val_beat_probabilities >= beat_decision_threshold, val_beat_probabilities
    )
    screening_threshold = _threshold_for_f2(val_window_labels, val_primary_window_risk, min_specificity=0.0)
    min_validation_specificity = 0.80
    threshold = _threshold_for_f2(val_window_labels, val_primary_window_risk, min_validation_specificity)
    accuracy_threshold = _threshold_for_accuracy(val_window_labels, val_primary_window_risk)
    val_end_to_end["window_metrics_including_missed_qrs"] = _classification_metrics(
        val_window_labels, val_primary_window_risk >= threshold, val_primary_window_risk
    )
    val_end_to_end["window_model_candidate_metrics"] = _classification_metrics(
        val_window_labels, val_window_model_risk >= 0.5, val_window_model_risk
    )
    val_end_to_end["primary_window_strategy"] = primary_window_strategy
    val_end_to_end["high_sensitivity_operating_point"] = {
        "decision_threshold": float(screening_threshold),
        "window_metrics_including_missed_qrs": _classification_metrics(
            val_window_labels, val_primary_window_risk >= screening_threshold, val_primary_window_risk
        ),
        "beat_metrics_including_missed_qrs": _classification_metrics(
            val_beat_labels, val_beat_probabilities >= beat_screening_threshold, val_beat_probabilities
        ),
    }
    val_end_to_end["accuracy_oriented_operating_point"] = {
        "decision_threshold": float(accuracy_threshold),
        "window_metrics_including_missed_qrs": _classification_metrics(
            val_window_labels, val_primary_window_risk >= accuracy_threshold, val_primary_window_risk
        ),
    }
    val_end_to_end["decision_threshold"] = float(threshold)

    test_frame = frame.iloc[test_idx]
    test_probabilities = model.predict_proba(test_frame[features])[:, 1]
    _, test_window_labels, test_window_risk = _window_targets_and_risk(
        test_frame["target"].to_numpy(), test_probabilities, test_frame["window_id"].to_numpy()
    )
    test_window_predictions = test_window_risk >= annotated_window_decision_threshold
    test_beat_predictions = test_probabilities >= beat_decision_threshold
    test_record_ids = test_frame["record_id"].unique()
    test_end_to_end = _end_to_end_ecg_evaluation(record_sources, test_record_ids, model, features, threshold)
    test_e2e_window_labels = np.asarray(test_end_to_end.pop("_window_labels"), dtype=int)
    test_e2e_window_risks = np.asarray(test_end_to_end.pop("_window_risks"), dtype=float)
    test_window_feature_rows = test_end_to_end.pop("_window_feature_rows")
    test_window_features = pd.DataFrame(test_window_feature_rows)[window_model_features]
    test_window_model_risk = window_model.predict_proba(test_window_features)[:, 1]
    test_primary_window_risk = test_window_model_risk if use_window_model else test_e2e_window_risks
    test_e2e_beat_labels = np.asarray(test_end_to_end.pop("_beat_labels"), dtype=int)
    test_e2e_beat_probabilities = np.asarray(test_end_to_end.pop("_beat_probabilities"), dtype=float)
    test_end_to_end["beat_model_max_score_metrics"] = _classification_metrics(
        test_e2e_window_labels, test_e2e_window_risks >= 0.5, test_e2e_window_risks
    )
    test_end_to_end["window_metrics_including_missed_qrs"] = _classification_metrics(
        test_e2e_window_labels, test_primary_window_risk >= threshold, test_primary_window_risk
    )
    test_end_to_end["window_model_candidate_metrics"] = _classification_metrics(
        test_e2e_window_labels, test_window_model_risk >= 0.5, test_window_model_risk
    )
    test_end_to_end["primary_window_strategy"] = primary_window_strategy
    test_end_to_end["beat_metrics_including_missed_qrs"] = _classification_metrics(
        test_e2e_beat_labels, test_e2e_beat_probabilities >= beat_decision_threshold, test_e2e_beat_probabilities
    )
    test_end_to_end["high_sensitivity_operating_point"] = {
        "decision_threshold": float(screening_threshold),
        "window_metrics_including_missed_qrs": _classification_metrics(
            test_e2e_window_labels, test_primary_window_risk >= screening_threshold, test_primary_window_risk
        ),
        "beat_metrics_including_missed_qrs": _classification_metrics(
            test_e2e_beat_labels,
            test_e2e_beat_probabilities >= beat_screening_threshold,
            test_e2e_beat_probabilities,
        ),
    }
    test_end_to_end["accuracy_oriented_operating_point"] = {
        "decision_threshold": float(accuracy_threshold),
        "window_metrics_including_missed_qrs": _classification_metrics(
            test_e2e_window_labels, test_primary_window_risk >= accuracy_threshold, test_primary_window_risk
        ),
    }
    evaluation = {
        "split_unit": "subject_id (records 201 and 202 are kept together)",
        "split_subjects": {
            "train": sorted(frame.iloc[train_idx].subject_id.astype(str).unique().tolist()),
            "validation": sorted(frame.iloc[val_idx].subject_id.astype(str).unique().tolist()),
            "test": sorted(frame.iloc[test_idx].subject_id.astype(str).unique().tolist()),
        },
        "split_records": {
            "train": sorted(frame.iloc[train_idx].record_id.astype(str).unique().tolist()),
            "validation": sorted(frame.iloc[val_idx].record_id.astype(str).unique().tolist()),
            "test": sorted(frame.iloc[test_idx].record_id.astype(str).unique().tolist()),
        },
        "sample_rate_hz": MODEL_FS,
        "channels": "two aligned ECG leads",
        "records": int(frame["record_id"].nunique()),
        "subjects": int(frame["subject_id"].nunique()),
        "skipped_records": skipped,
        "lead_layouts_by_record": lead_layouts,
        "counts": {
            "train_beats": int(len(train_idx)),
            "validation_beats": int(len(val_idx)),
            "test_beats": int(len(test_idx)),
            "test_windows": int(len(test_window_labels)),
        },
        "decision_threshold": float(threshold),
        "screening_threshold": float(screening_threshold),
        "accuracy_threshold": float(accuracy_threshold),
        "beat_decision_threshold": float(beat_decision_threshold),
        "beat_screening_threshold": float(beat_screening_threshold),
        "beat_accuracy_threshold": float(beat_accuracy_threshold),
        "annotated_window_decision_threshold": float(annotated_window_decision_threshold),
        "annotated_window_screening_threshold": float(annotated_window_screening_threshold),
        "annotated_window_accuracy_threshold": float(annotated_window_accuracy_threshold),
        "model_family": "lightgbm.LGBMClassifier",
        "model_selection_metric": "validation PR-AUC average precision on annotated beats; no test set used for model selection",
        "training_architecture_source": "Original single-lead LightGBM recipe from gpt-offecial1.ipynb retrained with dual-lead ECG features.",
        "expert_annotation_usage": "MIT-BIH atr reference annotations provide beat positions and binary training/evaluation labels; annotation symbols and labels are excluded from model input features. End-to-end inference and evaluation detect QRS automatically, using annotations only as reference for matching.",
        "selected_model_configuration": max(
            model_selection_metrics,
            key=lambda item: item["validation_PR_AUC_average_precision"],
        )["name"],
        "model_selection": model_selection_metrics,
        "window_model_candidate_family": "lightgbm.LGBMClassifier",
        "window_model_candidate_selection_metric": "validation PR-AUC average precision on automatic-QRS validation windows",
        "window_model_training_features": "Aggregated beat features from expert-marked training beats; validation and test features come from automatic dual-lead XQRS detections.",
        "primary_window_model_selection": window_model_selection_metrics,
        "beat_aggregation_validation_PR_AUC": beat_aggregation_validation_ap,
        "window_model_validation_PR_AUC": window_model_validation_ap,
        "primary_window_strategy": primary_window_strategy,
        "architecture": "Dual-lead LightGBM beat classifier with automatic QRS detection. A secondary window LightGBM is retained only when its validation PR-AUC beats max-beat-probability aggregation.",
        "threshold_tuning": (
            f"High-specificity threshold maximizes F2 subject to validation specificity >= {min_validation_specificity:.0%}. "
            "A second high-sensitivity screening threshold maximizes F2 without a specificity constraint. "
            "An accuracy-oriented threshold separately maximizes validation window accuracy. "
            "All thresholds use validation windows after automatic dual-lead QRS detection; each window is positive "
            "if it contains any annotated abnormal beat."
        ),
        "minimum_validation_specificity": min_validation_specificity,
        "validation_end_to_end_metrics": val_end_to_end,
        "test_end_to_end_metrics": test_end_to_end,
        "test_window_metrics": _classification_metrics(
            test_window_labels, test_window_predictions, test_window_risk
        ),
        "test_window_screening_metrics": _classification_metrics(
            test_window_labels,
            test_window_risk >= annotated_window_screening_threshold,
            test_window_risk,
        ),
        "test_window_accuracy_oriented_metrics": _classification_metrics(
            test_window_labels,
            test_window_risk >= annotated_window_accuracy_threshold,
            test_window_risk,
        ),
        "test_beat_metrics": _classification_metrics(
            test_frame["target"].to_numpy(), test_beat_predictions, test_probabilities
        ),
        "test_beat_screening_metrics": _classification_metrics(
            test_frame["target"].to_numpy(), test_probabilities >= beat_screening_threshold, test_probabilities
        ),
        "test_beat_accuracy_oriented_metrics": _classification_metrics(
            test_frame["target"].to_numpy(), test_probabilities >= beat_accuracy_threshold, test_probabilities
        ),
        "interpretation_limit": (
            "MIT-BIH is a research dataset with lead configurations that vary by record. "
            "The device electrode geometry must match training leads, and a separate device dataset is needed for validation."
        ),
    }
    bundle = {
        "model": model,
        "model_family": "lightgbm.LGBMClassifier",
        "model_selection": model_selection_metrics,
        "window_model": window_model,
        "window_model_family": "lightgbm.LGBMClassifier",
        "window_model_selection": window_model_selection_metrics,
        "window_model_features": window_model_features,
        "use_window_model": bool(use_window_model),
        "primary_window_strategy": primary_window_strategy,
        "features": features,
        "threshold": float(threshold),
        "screening_threshold": float(screening_threshold),
        "accuracy_threshold": float(accuracy_threshold),
        "beat_decision_threshold": float(beat_decision_threshold),
        "beat_screening_threshold": float(beat_screening_threshold),
        "beat_accuracy_threshold": float(beat_accuracy_threshold),
        "fs": MODEL_FS,
        "window_seconds": WINDOW_SECONDS,
        "evaluation": evaluation,
        "lead_layouts_by_record": lead_layouts,
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    _write_json(out / "arrhythmia_evaluation.json", evaluation)
    LOG.info("Arrhythmia evaluation saved to %s", out / "arrhythmia_evaluation.json")
    return evaluation


def make_bp_calibration(
    bp_bundle: dict[str, Any], reference_features: dict[str, float], reference_sbp: float, reference_dbp: float
) -> dict[str, float]:
    """Create a one-reading personalization offset from an external cuff reading."""
    x = pd.DataFrame([{name: reference_features[name] for name in bp_bundle["features"]}])
    predicted_sbp = float(bp_bundle["models"]["SBP"].predict(x)[0])
    predicted_dbp = float(bp_bundle["models"]["DBP"].predict(x)[0])
    return {
        "sbp_offset": float(reference_sbp - predicted_sbp),
        "dbp_offset": float(reference_dbp - predicted_dbp),
    }


def _live_ecg_rows(ecg1: np.ndarray, ecg2: np.ndarray, fs: int) -> list[dict[str, Any]]:
    peaks = detect_r_peaks_xqrs(ecg1, ecg2, fs)
    if len(peaks) < 4:
        raise ValueError("Not enough ECG peaks for arrhythmia analysis")
    return _ecg_window_rows(ecg1, ecg2, peaks, fs)


class WristbandV2:
    """Load trained bundles once, then process synchronized device windows."""

    def __init__(self, models_dir: str | Path, alert_limits: AlertLimits | None = None):
        model_root = Path(models_dir)
        bp_path = model_root / "bp_model.joblib"
        ecg_path = model_root / "arrhythmia_model_2lead.joblib"
        self.bp_bundle = joblib.load(bp_path) if bp_path.exists() else None
        self.ecg_bundle = joblib.load(ecg_path) if ecg_path.exists() else None
        self.alert_limits = alert_limits or AlertLimits()

    def predict(
        self,
        ecg_channel_1: Iterable[float],
        ecg_channel_2: Iterable[float],
        ppg: Iterable[float],
        spo2_percent: float | None,
        fs: int = MODEL_FS,
        bp_calibration: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        raw_ecg1 = _as_signal(ecg_channel_1, "ECG channel 1")
        raw_ecg2 = _as_signal(ecg_channel_2, "ECG channel 2")
        raw_ppg = _as_signal(ppg, "PPG")
        if not (len(raw_ecg1) == len(raw_ecg2) == len(raw_ppg)):
            raise ValueError("Both ECG channels and PPG must be synchronized and have equal lengths")
        ecg1 = _resample(raw_ecg1, fs)
        ecg2 = _resample(raw_ecg2, fs)
        ppg_signal = _resample(raw_ppg, fs)
        length = len(ecg1)
        if length < WINDOW_SAMPLES:
            raise ValueError(f"Provide at least {WINDOW_SECONDS} seconds of synchronized signals")
        ecg1, ecg2, ppg_signal = ecg1[-WINDOW_SAMPLES:], ecg2[-WINDOW_SAMPLES:], ppg_signal[-WINDOW_SAMPLES:]

        # The BP training source has one ECG lead, so keep that feature path
        # tied to the configured primary device lead. The second lead is used
        # by the dual-lead arrhythmia model below.
        bp_lead_used = 1
        try:
            vital = extract_vital_features(ecg1, ppg_signal, MODEL_FS)
        except ValueError:
            # A fallback lead keeps the device usable when its primary ECG
            # electrode loses contact; the report exposes which lead was used.
            vital = extract_vital_features(ecg2, ppg_signal, MODEL_FS)
            bp_lead_used = 2
        sbp = dbp = None
        calibrated = False
        if self.bp_bundle is not None:
            x = pd.DataFrame([{name: vital[name] for name in self.bp_bundle["features"]}])
            sbp = float(self.bp_bundle["models"]["SBP"].predict(x)[0])
            dbp = float(self.bp_bundle["models"]["DBP"].predict(x)[0])
            if bp_calibration is not None:
                if not {"sbp_offset", "dbp_offset"}.issubset(bp_calibration):
                    raise ValueError("BP calibration must include both SBP and DBP offsets")
                sbp_offset = float(bp_calibration["sbp_offset"])
                dbp_offset = float(bp_calibration["dbp_offset"])
                if not np.isfinite([sbp_offset, dbp_offset]).all():
                    raise ValueError("BP calibration offsets must be finite numbers")
                sbp += sbp_offset
                dbp += dbp_offset
                calibrated = True

        arrhythmia_risk = None
        arrhythmia_beat_risk = None
        arrhythmia_flag = None
        arrhythmia_screening_positive = None
        arrhythmia_threshold = None
        screening_threshold = None
        if self.ecg_bundle is not None:
            rows = _live_ecg_rows(ecg1, ecg2, MODEL_FS)
            x_ecg = pd.DataFrame(rows)[self.ecg_bundle["features"]]
            probabilities = self.ecg_bundle["model"].predict_proba(x_ecg)[:, 1]
            arrhythmia_beat_risk = float(np.max(probabilities))
            if self.ecg_bundle.get("use_window_model", "window_model" in self.ecg_bundle):
                window_features = _aggregate_ecg_feature_rows(rows, self.ecg_bundle["features"])
                x_window = pd.DataFrame([window_features])[self.ecg_bundle["window_model_features"]]
                arrhythmia_risk = float(self.ecg_bundle["window_model"].predict_proba(x_window)[0, 1])
            else:
                arrhythmia_risk = arrhythmia_beat_risk
            arrhythmia_threshold = float(self.ecg_bundle["threshold"])
            screening_threshold = float(self.ecg_bundle.get("screening_threshold", arrhythmia_threshold))
            arrhythmia_flag = bool(arrhythmia_risk >= arrhythmia_threshold)
            arrhythmia_screening_positive = bool(arrhythmia_risk >= screening_threshold)

        alerts: list[str] = []
        limits = self.alert_limits
        urgent = False
        review = False
        hr = vital["hr_bpm"]
        if spo2_percent is not None:
            spo2_percent = float(spo2_percent)
            if not 50 <= spo2_percent <= 100:
                raise ValueError("SpO2 must be between 50 and 100 percent")
            if spo2_percent <= limits.spo2_urgent:
                alerts.append("LOW_SPO2_URGENT_REVIEW")
                urgent = True
            elif spo2_percent <= limits.spo2_review:
                alerts.append("LOW_SPO2_REVIEW")
                review = True
        if hr <= limits.hr_low_urgent or hr >= limits.hr_high_urgent:
            alerts.append("HEART_RATE_URGENT_REVIEW")
            urgent = True
        elif hr <= limits.hr_low_review or hr >= limits.hr_high_review:
            alerts.append("HEART_RATE_REVIEW")
            review = True
        # The held-out dataset showed poor uncalibrated BP accuracy. Keep the
        # estimate visible for research, but do not let it drive alerts until
        # the user supplies an explicit cuff-derived calibration.
        if calibrated and sbp is not None and dbp is not None:
            if sbp >= limits.sbp_high_urgent or dbp >= limits.dbp_high_urgent:
                alerts.append("BLOOD_PRESSURE_URGENT_REVIEW")
                urgent = True
            elif sbp <= limits.sbp_low_review or sbp >= limits.sbp_high_review:
                alerts.append("BLOOD_PRESSURE_REVIEW")
                review = True
        if arrhythmia_screening_positive:
            alerts.append(
                "ECG_HIGH_SPECIFICITY_REVIEW" if arrhythmia_flag else "ECG_HIGH_SENSITIVITY_SCREEN_REVIEW"
            )
            review = True
        status = "URGENT_REVIEW" if urgent else ("REVIEW" if review else "NO_RULE_ALERT")
        return {
            "Final_Status": status,
            "Heart_Rate_BPM": round(hr, 1),
            "SpO2_Percent": None if spo2_percent is None else round(spo2_percent, 1),
            "Estimated_BP_mmHg": None if sbp is None else f"{round(sbp)}/{round(dbp)}",
            "Estimated_SBP_mmHg": None if sbp is None else float(sbp),
            "Estimated_DBP_mmHg": None if dbp is None else float(dbp),
            "BP_Calibrated": calibrated,
            "BP_Status": "CALIBRATED_RESEARCH_ESTIMATE" if calibrated else "UNCALIBRATED_RESEARCH_ONLY",
            "BP_Alerts_Enabled": calibrated,
            "BP_ECG_Lead_Used": bp_lead_used if self.bp_bundle is not None else None,
            "Pulse_Arrival_Time_ms": round(vital["pat_peak_mean_ms"], 1),
            "HRV_RMSSD_ms": round(vital["rmssd_ms"], 1),
            "ECG_Arrhythmia_Risk": None if arrhythmia_risk is None else round(arrhythmia_risk * 100.0, 1),
            "ECG_Arrhythmia_Beat_Risk": None if arrhythmia_beat_risk is None else round(arrhythmia_beat_risk * 100.0, 1),
            "ECG_Arrhythmia_Flag": arrhythmia_flag,
            "ECG_Arrhythmia_Screening_Positive": arrhythmia_screening_positive,
            "ECG_Arrhythmia_Threshold": None if arrhythmia_threshold is None else round(arrhythmia_threshold, 4),
            "ECG_Screening_Threshold": None if screening_threshold is None else round(screening_threshold, 4),
            "Systemic_Emergency_Risk": "HIGH_REVIEW" if urgent else ("REVIEW" if review else "NO_RULE_ALERT"),
            "Triggered_Alerts": alerts,
            "Alert_Method": "transparent configurable thresholds; not a trained emergency-probability model",
        }


def train_all(bp_samples_dir: str | Path, mitdb_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "blood_pressure": train_bp_model(bp_samples_dir, output),
        "arrhythmia": train_arrhythmia_model(mitdb_dir, output),
    }
    cache_dir = output / ".bp_feature_cache_v2"
    if cache_dir.exists() and cache_dir.resolve().parent == output.resolve():
        shutil.rmtree(cache_dir)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train the two-lead smart wristband prototype")
    parser.add_argument("--bp-samples", required=True, help="Folder containing the BP dataset rec_*.csv files")
    parser.add_argument("--mitdb", required=True, help="Folder containing MIT-BIH WFDB records or CSV files and annotations")
    parser.add_argument("--output", default="models_v2", help="Directory for models and evaluation reports")
    args = parser.parse_args()
    result = train_all(args.bp_samples, args.mitdb, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
