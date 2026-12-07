"""Replay MIT-BIH sequentially through the deployment stream (no lookahead).

Frozen weights; reference annotations are read only for scoring after inference.
Every unmatched reference, including startup/tail beats, counts against the
strict end-to-end accuracy. The historical offline report is not overwritten.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
from scipy.signal import resample_poly
import wfdb

from ecg_research_runtime import ROOT, FS, BEFORE, AFTER, NORMAL, ABNORMAL, match_peaks
from train_ecg_improvement import COMPARISON, TEST, counts, metric
from wristband_stream import WristbandStream


def replay(record_id, stream):
    stream.reset()
    path = ROOT / "datasets" / "mitdb" / record_id
    rec = wfdb.rdrecord(str(path))
    raw = resample_poly(np.asarray(rec.p_signal[:, :2], dtype=np.float32), 25, 72, axis=0)
    beats, update_elapsed = [], []
    start_clock = time.perf_counter()
    for start in range(0, len(raw), stream.fs):
        chunk = raw[start:start+stream.fs]
        t = time.perf_counter()
        events = stream.feed_samples(start, chunk[:,0], chunk[:,1], now=(start+len(chunk))/stream.fs)
        duration = time.perf_counter()-t
        for event in events:
            if event["type"] == "ecg":
                update_elapsed.append(duration)
                beats.extend(event["beats"])
    run_seconds = time.perf_counter()-start_clock
    positions = np.rint(np.asarray([b["time_seconds"] for b in beats])*FS).astype(np.int64)
    assert np.all(np.diff(positions) > 0), "The stream emitted duplicate or out-of-order decisions"
    # Only after all simulated device packets have arrived, load expert labels.
    ann = wfdb.rdann(str(path), "atr")
    references = [(int(p), int(s in ABNORMAL)) for p,s in zip(ann.sample,ann.symbol)
                  if s in NORMAL or s in ABNORMAL]
    refs, labels = np.asarray(references, dtype=np.int64).T
    eligible = (refs >= BEFORE) & (refs+AFTER <= int(np.ceil(len(raw)*FS/stream.fs)))
    refs, labels = refs[eligible], labels[eligible]
    row = dict(labels=labels, variants={"stream": dict(positions=positions, matches=match_peaks(refs,positions))})
    c = counts(row, "stream", [b["abnormal_probability"] for b in beats], stream.engine.ecg.bundle["threshold"])
    return metric(c), np.asarray([b["decision_delay_seconds"] for b in beats]), np.asarray(update_elapsed), run_seconds


def timing(values):
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "max": float(np.max(values))} if len(values) else {}


def aggregate(per, ids):
    items = [per[r]["counts"] for r in sorted(ids)]
    return metric({key: sum(item[key] for item in items) for key in items[0]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--records", nargs="+", default=sorted(TEST), choices=sorted(TEST))
    args = p.parse_args()
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    # Keep the original confirmation-only benchmark reproducible even if the
    # independent provisional model is installed.
    stream = WristbandStream(enable_rapid=False)
    assert stream.engine.model_name == "candidate"
    results, latencies, durations, total_time = {}, [], [], 0.0
    for record in args.records:
        metrics, delay, runtime, wall = replay(record, stream)
        results[record] = metrics
        latencies.extend(delay); durations.extend(runtime); total_time += wall
        print(f"{record}: strict accuracy {metrics['strict_end_to_end_accuracy']:.2%}, "
              f"abnormal sensitivity {metrics['abnormal_sensitivity']:.2%}, "
              f"reference beats {metrics['counts']['references']}, "
              f"wall {wall:.1f}s; delay {timing(delay)}", flush=True)
    ids = set(results)
    out = dict(mode="RESEARCH_ONLY", model="frozen_candidate", fs=stream.fs,
               window_seconds=stream.window_samples/stream.fs, update_seconds=stream.ecg_step/stream.fs,
               packet_seconds=1, context_beats_each_side=stream.context_beats,
               strict_misses_include_unfinalized_boundaries=True, records=results,
               metrics=aggregate(results, ids), delay_seconds=timing(latencies),
               update_runtime_seconds=timing(durations), replay_wall_seconds=total_time,
               no_new_training=True, note="Recorded signal replay, not a device/clinical validation.")
    if COMPARISON <= ids:
        out["historical_five_records"] = aggregate(results, COMPARISON)
    if TEST <= ids:
        out["historical_seven_records"] = aggregate(results, TEST)
    print(json.dumps({k:v for k,v in out.items() if k != "records"}, indent=2), flush=True)
    if TEST <= ids:
        path = ROOT / "models_v2" / "ecg_improvement" / "streaming_evaluation.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("Saved models_v2/ecg_improvement/streaming_evaluation.json", flush=True)


if __name__ == "__main__":
    main()
