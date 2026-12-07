"""Smoke-test integration with real ECG, synthetic PPG and supplied SpO2.

This verifies dataflow and quality statuses, NOT the clinical accuracy of BP
or oxygen measurements. No physical sensors are connected during this test.
"""
import json
import warnings

import numpy as np
from scipy.signal import resample_poly
import wfdb

from ecg_research_runtime import ROOT
from smart_wristband_v2 import detect_r_peaks
from wristband_stream import WristbandStream


def main():
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    s = WristbandStream()
    record = wfdb.rdrecord(str(ROOT / "datasets" / "mitdb" / "103"), sampto=360*40)
    raw = resample_poly(record.p_signal[:, :2].astype(np.float32), 25, 72, axis=0)
    peak_positions = detect_r_peaks(raw[:, 0], None, s.fs)
    ppg = np.zeros(len(raw), dtype=np.float32)
    tt = np.arange(len(raw))
    for peak in peak_positions:
        ppg += np.exp(-.5*((tt-peak-.24*s.fs)/(.07*s.fs))**2)
    ecg_times, rapid_times, bp = [], [], []
    for start in range(0, len(raw), s.fs):
        stop = min(start+s.fs, len(raw))
        events = s.feed_packet(dict(type="samples", start_sample=start, fs=s.fs,
                                    ecg_1=raw[start:stop, 0], ecg_2=raw[start:stop, 1], ppg=ppg[start:stop]),
                               now=stop/s.fs)
        for e in events:
            json.dumps(e, allow_nan=False)
            if e["type"] == "ecg":
                ecg_times.extend(b["time_seconds"] for b in e["beats"])
            if e["type"] == "ecg_preliminary":
                assert e["provisional"] and not e["alerts_enabled"]
                assert all(b["provisional"] and "abnormal" not in b for b in e["beats"])
                rapid_times.extend(b["time_seconds"] for b in e["beats"])
            if e["type"] == "blood_pressure" and "systolic_mmHg" in e:
                bp.append(e)
    assert ecg_times and np.all(np.diff(ecg_times) > .1)
    assert bp and all(not e["alerts_enabled"] for e in bp)
    print(f"PASS: {len(ecg_times)} distinct finalized ECG beats; {len(bp)} numeric BP updates (synthetic PPG only)")
    if s.rapid is not None:
        assert rapid_times and np.all(np.diff(rapid_times)>.1)
        print(f"PASS: {len(rapid_times)} distinct provisional ECG beats; separate from final decisions")
    assert s.feed_oxygen(len(raw), 90, True, now=40)[0]["notification_level"] == "CRITICAL_REVIEW"
    try:
        s.feed_oxygen(len(raw), 99, True, now=40)
        raise AssertionError("Repeated oxygen packet accepted")
    except ValueError:
        pass
    assert s.feed_oxygen(len(raw)+1, 96, False, now=40.1)[0]["status"] == "UNRELIABLE_SIGNAL"
    assert s.feed_oxygen(len(raw)+2, 98, True, now=40.2)[0]["status"] == "TYPICAL_READING_RANGE"
    assert any(e["status"] == "STREAM_STALE" for e in s.tick(now=46))
    assert any(e["status"] == "STALE_READING" for e in s.tick(now=51))
    print("PASS: independent SpO2, low/invalid reading, duplicate prevention and timeout")
    start = len(raw)+2*s.fs
    result = s.feed_samples(start, raw[:s.fs,0], raw[:s.fs,1], now=52)
    assert any(e["status"] == "SAMPLE_GAP" for e in result)
    assert not s.tick(now=52)
    try:
        s.feed_samples(start, raw[:s.fs,0], raw[:s.fs,1], now=52.1)
        raise AssertionError("Repeated ECG packet accepted")
    except ValueError:
        pass
    for i in range(1,8):
        result = s.feed_samples(start+i*s.fs, raw[i*s.fs:(i+1)*s.fs,0],
                                raw[i*s.fs:(i+1)*s.fs,1], now=52+i)
    assert any(e["type"] == "blood_pressure" and e["status"] == "UNAVAILABLE" for e in result)
    assert s.feed_packet({"type": "reset"})[0]["status"] == "SESSION_RESET"
    assert s.expected_sample is None and s.last_spo2_index is None
    print("PASS: gap detection, duplicate sample rejection, absent PPG, session reset")


if __name__ == "__main__":
    main()
