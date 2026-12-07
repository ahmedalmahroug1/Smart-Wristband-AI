"""Independent early ECG classifier; no following-beat features.

The detector and waveform filters see only samples already received. Each
decision waits for 0.7 s of waveform after the R peak, not nine later beats.
These outputs are provisional; the existing confirmation path is unchanged.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

from ecg_research_runtime import FS, BEFORE, ROOT, detect_cardia, match_peaks, refine, to_360

RAPID_VERSION = 1
WINDOW_SECONDS = 30
UPDATE_SECONDS = 1
MIN_SECONDS = 4
RIGHT_GUARD = int(.70 * FS)
MODEL_PATH = ROOT / "models_v2" / "ecg_improvement" / "ecg_rapid.joblib"
NARROW_SOS = butter(3, (5, 15), btype="bandpass", fs=FS, output="sos")
MORPH_SOS = butter(3, (.5, 45), btype="bandpass", fs=FS, output="sos")


def _filter(raw, sos):
    return sosfiltfilt(sos, raw, axis=0).astype(np.float32)


def _detector(raw):
    narrow = _filter(raw[:, 0], NARROW_SOS)
    peaks = []
    # Both leads use the same alignment/consensus rule as confirmation, but
    # retain recent R peaks after their shorter waveform guard has elapsed.
    for i in range(2):
        p = refine(detect_cardia(raw[:, i]), narrow)
        peaks.append(p[(p >= BEFORE) & (p + RIGHT_GUARD <= len(raw))])
    a, b = peaks
    m = match_peaks(a, b)
    agreed = np.asarray([(int(a[i])+int(b[j]))//2 for i,j in m.items()], dtype=np.int64)
    return np.sort(np.concatenate((agreed, np.delete(a, list(m)))))


def _trailing_median(a, radius=8):
    # Left padding ONLY. Never use waveforms or RR intervals of following beats.
    pad = [(radius, 0)] + [(0, 0)]*(a.ndim-1)
    windows = sliding_window_view(np.pad(a, pad, mode="edge"), radius+1, axis=0)
    return np.median(windows, axis=-1)


def _past(a, n=1):
    return a[np.maximum(0, np.arange(len(a))-n)]


def rapid_features(morph, positions):
    """Rhythm and morphology of the current and preceding detected beats."""
    p = np.asarray(positions, dtype=np.int64)
    if not len(p):
        return np.empty((0, 0), dtype=np.float32)
    eps = 1e-6
    blocks = []

    def add(x):
        blocks.append(np.asarray(x, dtype=np.float32).reshape(len(p), -1))

    prev = np.r_[.8, np.diff(p)/FS]
    med = np.maximum(_trailing_median(prev), .1)
    for v in (prev, _past(prev), _past(prev, 2), _past(prev, 3)):
        add(v); add(v/med)
    add(med); add(prev/np.maximum(_past(prev), .1)); add(prev-_past(prev))
    add(_trailing_median(np.abs(prev-_past(prev))))
    add(np.minimum(np.arange(len(p)), 8)/8)

    offsets = np.arange(-90, 162, 3)
    qrs = np.abs(offsets) <= 30
    pre, post = offsets < -30, offsets > 30
    for lead in range(2):
        wave = morph[p[:, None]+offsets[None, :], lead]
        wave -= np.median(wave[:, :12], axis=1, keepdims=True)
        amp = np.maximum(np.max(np.abs(wave[:, qrs]), axis=1), eps)
        local_amp = np.maximum(_trailing_median(amp), eps)
        relative, normalized = wave/local_amp[:,None], wave/amp[:,None]
        peak = wave[np.arange(len(p)), np.argmax(np.abs(wave[:,qrs]), axis=1)+np.flatnonzero(qrs)[0]]
        aligned = normalized*np.where(peak<0,-1,1)[:,None]
        template = _trailing_median(aligned)
        diff = aligned-template
        add(relative); add(aligned[:,::2]); add(amp); add(amp/local_amp); add(peak/amp)
        for subset in (qrs, pre, post):
            w,t = aligned[:,subset],template[:,subset]
            add(np.mean(w,axis=1)); add(np.std(w,axis=1)); add(np.ptp(w,axis=1))
            add(np.mean(np.abs(w-t),axis=1))
            wc,tc=w-w.mean(axis=1,keepdims=True),t-t.mean(axis=1,keepdims=True)
            add(np.sum(wc*tc,axis=1)/(np.sqrt(np.sum(wc**2,axis=1)*np.sum(tc**2,axis=1))+eps))
        add(np.mean(np.abs(diff),axis=1))
        add(np.mean(np.abs(aligned-_past(aligned)),axis=1))
        add(np.mean(np.abs(aligned-_past(aligned,2)),axis=1))
        add(np.mean(np.abs(aligned[:,qrs])>=.25,axis=1)); add(np.mean(np.abs(aligned[:,qrs])>=.5,axis=1))
        add(np.mean(np.abs(np.diff(aligned,axis=1)),axis=1)); add(np.mean(np.abs(np.diff(relative,axis=1)),axis=1))
    return np.nan_to_num(np.concatenate(blocks,axis=1),nan=0.0,posinf=0.0,neginf=0.0)


class RapidBeatTracker:
    """Extract features once for each newly detected beat, on received data."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.watermark = -np.inf

    def extract(self, raw, fs, start_sample):
        raw = np.asarray(raw, dtype=np.float32)
        # Fixed bounded lookback in both training and deployment.
        if len(raw)>WINDOW_SECONDS*fs:
            offset = len(raw)-WINDOW_SECONDS*fs
            start_sample += offset
            raw=raw[offset:]
        invalid=np.flatnonzero(~np.isfinite(raw).all(axis=1))
        if len(invalid):
            skip=int(invalid[-1]+1)
            start_sample+=skip; raw=raw[skip:]
        if len(raw)<MIN_SECONDS*fs:
            return np.empty(0), np.empty((0,0),dtype=np.float32)
        # An old usable segment must not masquerade as current ECG.
        if np.any(np.std(raw[-2*fs:],axis=0)<1e-10):
            raise ValueError("Current ECG signal is flat")
        sig=to_360(raw,fs)
        pos=_detector(sig)
        absolute=pos/FS+start_sample/fs
        indices=np.flatnonzero(absolute>self.watermark+.1)
        if not len(indices):
            return np.empty(0),np.empty((0,0),dtype=np.float32)
        # Be robust to minor peak shifts and avoid duplicate adjacent output.
        unique=[]
        last=self.watermark
        for i in indices:
            if absolute[i]>last+.1:
                unique.append(i); last=absolute[i]
        indices=np.asarray(unique,dtype=np.int64)
        first=max(0,indices[0]-10)
        features=rapid_features(_filter(sig,MORPH_SOS),pos[first:])
        self.watermark=float(absolute[indices[-1]])
        return absolute[indices],features[indices-first]


class RapidECG:
    def __init__(self, bundle_path=MODEL_PATH):
        import joblib
        self.bundle=joblib.load(bundle_path)
        if self.bundle.get("feature_version")!=RAPID_VERSION:
            raise ValueError("Unsupported rapid ECG feature version")
        self.tracker=RapidBeatTracker()

    def reset(self):
        self.tracker.reset()

    def predict(self, raw, fs, start_sample):
        times,features=self.tracker.extract(raw,fs,start_sample)
        if not len(times):
            return times,np.empty(0),np.empty(0,dtype=bool)
        prob=self.bundle["model"].predict_proba(features,num_threads=1)[:,1]
        return times,prob,prob>=self.bundle["threshold"]
