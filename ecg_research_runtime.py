"""Two-lead ECG research inference shared by training and the device host."""

from __future__ import annotations

from math import gcd
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
from third_party.cardia.cardia_pan_tompkins import detect_cardia

FS = 360
BEFORE = AFTER = 1000
TOL = 36
NORMAL = set("NLRejBn")
ABNORMAL = set("AaJSVE!rF/fQ?")
FEATURE_VERSION = 1


def to_360(raw, fs):
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 2:
        raise ValueError("Expected synchronized ECG samples with shape (N, 2)")
    if not isinstance(fs, (int, np.integer)) or fs <= 0:
        raise ValueError("Sampling rate must be a positive integer")
    if not np.all(np.isfinite(x)) or np.any(np.std(x, axis=0) < 1e-10):
        raise ValueError("ECG has invalid or flat channels")
    d = gcd(int(fs), FS)
    return resample_poly(x, FS // d, int(fs) // d, axis=0).astype(np.float32) if fs != FS else x


def band(x, lo, hi):
    return sosfiltfilt(butter(3, (lo, hi), btype="bandpass", fs=FS, output="sos"), x, axis=0).astype(np.float32)


def refine(peaks, detection, radius=18):
    points = []
    for p in peaks:
        lo, hi = max(0, int(p) - radius), min(len(detection), int(p) + radius + 1)
        if lo < hi:
            points.append(lo + int(np.argmax(np.abs(detection[lo:hi]))))
    if not points:
        return np.empty(0, dtype=np.int64)
    chunks = [[p] for p in sorted(set(points))]
    merged = [chunks[0]]
    for chunk in chunks[1:]:
        if chunk[0] - merged[-1][-1] <= int(0.08 * FS):
            merged[-1].extend(chunk)
        else:
            merged.append(chunk)
    return np.asarray([int(np.median(c)) for c in merged], dtype=np.int64)


def match_peaks(refs, detections, tolerance=TOL):
    """Chronological one-to-one matching, which is also used for all scoring."""
    used = set()
    matches = {}
    for i, ref in enumerate(refs):
        lo = np.searchsorted(detections, ref - tolerance)
        hi = np.searchsorted(detections, ref + tolerance, side="right")
        candidates = [j for j in range(lo, hi) if j not in used]
        if candidates:
            j = min(candidates, key=lambda k: abs(int(detections[k]) - int(ref)))
            used.add(j)
            matches[i] = j
    return matches


def detector_options(raw):
    narrow = band(raw[:, 0], 5, 15)
    result = {}
    for lead in (0, 1):
        p = refine(detect_cardia(raw[:, lead]), narrow)
        result[f"cardia_lead{lead + 1}"] = p[(p >= BEFORE) & (p + AFTER <= len(raw))]
    p1, p2 = result["cardia_lead1"], result["cardia_lead2"]
    # When both agree, corroborate the beat. When they disagree, retain the
    # primary detector's additional beats. No reference annotations are used.
    m = match_peaks(p1, p2)
    pairs = np.asarray([(int(p1[i]) + int(p2[j])) // 2 for i, j in m.items()], dtype=np.int64)
    extra = np.delete(p1, list(m.keys()))
    result["cardia_primary_consensus"] = np.sort(np.concatenate([pairs, extra]))
    return result


def shift(a, k):
    return a[np.clip(np.arange(len(a)) + k, 0, len(a) - 1)]


def rolling_median(a, radius=8):
    if not len(a):
        return a
    pad = [(radius, radius)] + [(0, 0)] * (a.ndim - 1)
    windows = sliding_window_view(np.pad(a, pad, mode="edge"), 2*radius + 1, axis=0)
    return np.median(windows, axis=-1)


def beat_features(morph, positions):
    """Local, label-free rhythm and two-lead waveform features at detected peaks.

    A local template uses nearby detected beats, never expert-labelled normal
    beats. The rolling RR-difference feature depends on nine following and
    preceding beats; a live implementation must wait and mark edges provisional.
    """
    p = np.asarray(positions, dtype=np.int64)
    if not len(p):
        return np.empty((0, 0), dtype=np.float32)
    eps = 1e-6
    blocks = []
    def add(x):
        x = np.asarray(x, dtype=np.float32)
        blocks.append(x.reshape(len(p), -1))

    if len(p) > 1:
        prev = np.r_[p[1] - p[0], np.diff(p)] / FS
        nxt = np.r_[np.diff(p), p[-1] - p[-2]] / FS
    else:
        prev = nxt = np.full(len(p), 0.8)
    rr_med = rolling_median(prev)
    rr_med = np.maximum(rr_med, 0.1)
    for v in (prev, nxt, shift(prev, -1), shift(nxt, 1), shift(prev, -2), shift(nxt, 2)):
        add(v); add(v / rr_med)
    add(rr_med); add(prev / np.maximum(nxt, .1)); add(nxt - prev)
    add((prev + nxt) / (2 * rr_med)); add(np.abs(prev - shift(prev, -1)))
    add(rolling_median(np.abs(prev - nxt)))

    offsets = np.arange(-90, 162, 3)
    qrs = np.abs(offsets) <= 30
    pre = offsets < -30
    post = offsets > 30
    for lead in range(2):
        wave = morph[p[:, None] + offsets[None, :], lead]
        wave = wave - np.median(wave[:, :12], axis=1, keepdims=True)
        amp = np.maximum(np.max(np.abs(wave[:, qrs]), axis=1), eps)
        local_amp = np.maximum(rolling_median(amp), eps)
        relative = wave / local_amp[:, None]
        normalized = wave / amp[:, None]
        peak = wave[np.arange(len(p)), np.argmax(np.abs(wave[:, qrs]), axis=1) + np.flatnonzero(qrs)[0]]
        aligned = normalized * np.where(peak < 0, -1, 1)[:, None]
        template = rolling_median(aligned)
        diff = aligned - template
        add(relative); add(aligned[:, ::2]); add(amp); add(amp / local_amp); add(peak / amp)
        for subset in (qrs, pre, post):
            w = aligned[:, subset]
            t = template[:, subset]
            add(np.mean(w, axis=1)); add(np.std(w, axis=1)); add(np.ptp(w, axis=1))
            add(np.mean(np.abs(w - t), axis=1))
            wc = w - w.mean(axis=1, keepdims=True); tc = t - t.mean(axis=1, keepdims=True)
            add(np.sum(wc*tc, axis=1) / (np.sqrt(np.sum(wc**2, axis=1)*np.sum(tc**2, axis=1)) + eps))
        add(np.mean(np.abs(diff), axis=1))
        add(np.mean(np.abs(aligned - shift(aligned, -1)), axis=1))
        add(np.mean(np.abs(aligned - shift(aligned, 1)), axis=1))
        add(np.mean(np.abs(aligned[:, qrs]) >= .25, axis=1)); add(np.mean(np.abs(aligned[:, qrs]) >= .5, axis=1))
        add(np.mean(np.abs(np.diff(aligned, axis=1)), axis=1))
        add(np.mean(np.abs(np.diff(relative, axis=1)), axis=1))

    return np.nan_to_num(np.concatenate(blocks, axis=1), nan=0.0, posinf=0.0, neginf=0.0)


def prepare_record(raw, fs):
    signal = to_360(raw, fs)
    morph = band(signal, .5, 45)
    return signal, morph, detector_options(signal)


class ResearchECG:
    def __init__(self, bundle_path):
        import joblib
        self.bundle = joblib.load(bundle_path)
        if self.bundle["feature_version"] != FEATURE_VERSION:
            raise ValueError("Unsupported feature schema")

    def predict(self, raw, fs):
        _, morph, detectors = prepare_record(raw, fs)
        positions = detectors[self.bundle["detector"]]
        features = beat_features(morph, positions)
        probability = self.bundle["model"].predict_proba(features)[:, 1] if len(positions) else np.empty(0)
        return positions / FS, probability, probability >= self.bundle["threshold"]


class LegacyFusionTCN:
    """The original 50/50 Cardia + Mazder1 binary ensemble, for comparison."""
    def __init__(self):
        import importlib.util
        import torch
        upstream = ROOT / "mazder1_upstream_sparse"
        if not (upstream / "checkpoints" / "2class").is_dir():
            raise FileNotFoundError("Optional historical Mazder1 baseline is not installed; see docs/REPRODUCIBILITY.md")
        if str(upstream) not in sys.path:
            sys.path.insert(0, str(upstream))
        from config.config import cfg
        from models.fusion import build_model as build_fusion
        from models.tcn import build_model as build_tcn
        # Load only the upstream signal processing helpers; avoid importing
        # the upstream data package's unrelated Hugging Face loader.
        spec = importlib.util.spec_from_file_location("mazder_signal_processing", upstream / "data" / "preprocessing.py")
        self.preprocessing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.preprocessing)
        cfg.data.binary = True
        cfg.model.num_classes = cfg.data.num_classes = 2
        cfg.data.n_leads = 2
        cfg.data.fs = FS
        cfg.model.task = "classification"
        self.torch = torch
        torch.set_num_threads(min(6, torch.get_num_threads()))
        checkpoint = upstream / "checkpoints" / "2class"
        self.fusion = build_fusion(task="classification").cpu().eval()
        self.tcn = build_tcn(task="classification").cpu().eval()
        # These are the original, locally stored project weights. Do not load
        # checkpoints supplied by an untrusted source.
        self.fusion.load_state_dict(torch.load(checkpoint / "fusion_20260331_180129.pt", map_location="cpu", weights_only=False)["model"])
        self.tcn.load_state_dict(torch.load(checkpoint / "tcn_20260330_193043.pt", map_location="cpu", weights_only=False)["model"])
        self.mu = np.asarray([-0.0008821, -0.00052059], dtype=np.float32)
        self.std = np.asarray([0.3362292, 0.3174637], dtype=np.float32)

    def predict(self, raw, fs):
        signal = to_360(raw, fs)
        filtered = self.preprocessing.preprocess_record_filtered(
            signal, fs=360, target_fs=360, lowcut=.05, highcut=150.,
            filter_order=4, notch_freq=50., notch_quality=30., normalize=None,
        )
        narrow = self.preprocessing.butter_bandpass_filter(filtered[:, 0],5.,15.,fs=360,order=4)
        # Match the historical refinement and clustering exactly.
        points = []
        for p in detect_cardia(signal[:, 1]):
            lo,hi=max(0,int(p)-18),min(len(narrow),int(p)+19)
            if lo < hi:
                points.append(lo+int(np.argmax(np.abs(narrow[lo:hi]))))
        clusters=[]
        for p in sorted(points):
            if not clusters or p-clusters[-1][-1]>int(.08*FS):
                clusters.append([p])
            else:
                clusters[-1].append(p)
        positions=np.asarray([int(np.median(c)) for c in clusters],dtype=np.int64)
        positions=positions[(positions>=BEFORE)&(positions+AFTER<=len(signal))]
        chunks=[]
        with self.torch.inference_mode():
            for start in range(0,len(positions),128):
                batch=np.stack([(filtered[p-BEFORE:p+AFTER].astype(np.float32)-self.mu)/self.std for p in positions[start:start+128]])
                x=self.torch.from_numpy(batch)
                a=self.torch.softmax(self.fusion(x),dim=1)[:,1]
                b=self.torch.softmax(self.tcn(x),dim=1)[:,1]
                chunks.append(((a+b)*.5).cpu().numpy())
        prob=np.concatenate(chunks) if chunks else np.empty(0)
        return positions/FS,prob,prob>=.5
