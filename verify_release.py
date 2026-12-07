"""Standalone engineering smoke test, using NO raw dataset by default.

Optional --record points to a locally acquired WFDB recording (without
extension). PPG and SpO2 remain simulated in either mode. No clinical
performance statistics are produced or claimed by this check.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
from scipy.signal import resample_poly
from math import gcd
from release_integrity import verify_weights

FS = 125


def signals(record=None, seconds=60):
    from smart_wristband_v2 import detect_r_peaks

    t = np.arange(seconds * FS) / FS
    if record:
        import wfdb
        original = wfdb.rdrecord(record, channels=[0, 1])
        d = gcd(FS, int(original.fs))
        ecg = resample_poly(original.p_signal[:int(seconds * original.fs)],
                            FS // d, int(original.fs) // d, axis=0)
        t = np.arange(len(ecg)) / FS
        positions = detect_r_peaks(ecg[:, 0], None, FS) / FS
    else:
        # Deterministic fictional signal, not a clinical example.
        positions = np.arange(0.6, seconds - 0.3, 0.79)
        e = .013 * np.sin(2 * np.pi * .34 * t)
        def gaussian(center, width):
            return np.exp(-.5 * ((t - center) / width) ** 2)
        for r in positions:
            e += (.08 * gaussian(r-.18,.04) - .16*gaussian(r-.025,.014)
                  + 1.1*gaussian(r,.015) - .20*gaussian(r+.027,.018)
                  + .22*gaussian(r+.23,.065))
        ecg = np.column_stack((e, .78*e+.012*np.sin(2*np.pi*.4*t)))
    ppg = .04 + .009*np.sin(2*np.pi*.18*t)
    for r in positions:
        ppg += np.exp(-.5*((t-r-.24)/.075)**2) + .13*np.exp(-.5*((t-r-.43)/.1)**2)
    return ecg.astype(np.float32), ppg.astype(np.float32)


def replay(stream, ecg, ppg, calibrate=False):
    beats = []
    tally = dict(final=0, rapid=0, pressure=0, calibrated=0, oxygen=0, resolutions=0)
    seen_ids = set()
    for start in range(0, len(ecg), FS):
        end = min(start + FS, len(ecg))
        if calibrate and start == 30*FS:
            ref = stream.engine.bp.calibrate_from_cuff(
                ecg[start-8*FS:start, 0], ppg[start-8*FS:start],
                120, 80, ecg[start-8*FS:start, 1], fs=FS)
            json.dumps(ref, allow_nan=False)
            stream.bp_calibration = ref
        events = stream.feed_packet(dict(type="samples", fs=FS, start_sample=start,
                                         ecg_1=ecg[start:end,0], ecg_2=ecg[start:end,1],
                                         ppg=ppg[start:end]), now=end/FS)
        if (start//FS) % 8 == 0:
            events += stream.feed_oxygen(end, 98, True, now=end/FS)
        for e in events:
            json.dumps(e, allow_nan=False)
            if e["type"] in ("ecg", "ecg_preliminary"):
                final = e["type"] == "ecg"
                key = "abnormal" if final else "preliminary_abnormal"
                if not final:
                    assert e["provisional"] and not e["alerts_enabled"]
                for beat in e["beats"]:
                    if not final:
                        assert "abnormal" not in beat
                        if "beat_id" in beat:
                            assert beat["beat_id"] not in seen_ids
                            seen_ids.add(beat["beat_id"])
                    beats.append((e["type"], beat["time_seconds"], beat["abnormal_probability"], beat[key]))
                    tally["final" if final else "rapid"] += 1
            elif e["type"] == "ecg_preliminary_resolution":
                assert not e["alerts_enabled"]
                tally["resolutions"] += 1
            elif e["type"] == "blood_pressure" and "systolic_mmHg" in e:
                assert e["systolic_mmHg"] > e["diastolic_mmHg"] > 0 and not e["alerts_enabled"]
                tally["pressure"] += 1
                tally["calibrated"] += int(e["calibrated"])
            elif e["type"] == "oxygen_saturation":
                tally["oxygen"] += 1
    assert all(tally[k] > 0 for k in ("final","rapid","pressure","oxygen")), tally
    if calibrate:
        assert tally["calibrated"] > 0, tally
    return beats, tally


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", help="Optional local WFDB record path (without extension)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    print(f"PASS: {verify_weights()} frozen weight artifacts SHA-256 verified", flush=True)
    from wristband_stream import WristbandStream
    from experiments_v3.wristband_v3 import WristbandV3
    ecg,ppg = signals(args.record)
    v2 = WristbandStream()
    original, counts = replay(v2,ecg,ppg)
    print("PASS V2:",counts,flush=True)
    mixed = WristbandV3(use_new_ecg=False,bp_version="v4_selected")
    decisions,counts = replay(mixed,ecg,ppg,calibrate=True)
    assert decisions == original, "V4 BP integration changed V2 ECG outputs"
    print("PASS V2 + V4: identical ECG outputs;",counts,flush=True)
    full = WristbandV3(use_new_ecg=True,bp_version="v4_selected")
    _, counts = replay(full,ecg,ppg,calibrate=True)
    assert counts["resolutions"] > 0, counts
    assert full.feed_oxygen(len(ecg)+1,90,True,now=len(ecg)/FS)[0]["notification_level"] == "CRITICAL_REVIEW"
    try:
        full.feed_oxygen(len(ecg)+10000,98,True,now=len(ecg)/FS)
        raise AssertionError("Future oxygen reading accepted")
    except ValueError:
        pass
    full.reset()
    assert full.bp_calibration is None and not full.pending
    print("PASS V3 + V4:",counts,"and session reset, oxygen timestamp validation",flush=True)
    print("ENGINEERING SMOKE ONLY — no clinical or sensor accuracy claim.",flush=True)


if __name__ == "__main__":
    main()
