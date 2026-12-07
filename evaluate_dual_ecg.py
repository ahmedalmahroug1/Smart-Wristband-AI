"""Regression-check original final decisions with the rapid path enabled.

Scores the actual combined streaming interface on all seven historical records.
The baseline report is read, never rewritten. Its counts must match exactly.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import numpy as np
from scipy.signal import resample_poly
import wfdb

from ecg_research_runtime import ROOT, FS, BEFORE, AFTER, NORMAL, ABNORMAL, match_peaks
from train_ecg_improvement import COMPARISON, TEST, counts, metric
from wristband_stream import WristbandStream

OUT=ROOT/"models_v2"/"ecg_improvement"


def timing(x):
    return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))


def evaluate(beats,refs,labels,length,threshold,rapid=False):
    pos=np.rint(np.asarray([b["time_seconds"] for b in beats])*FS).astype(np.int64)
    assert np.all(np.diff(pos)>0)
    prob=np.asarray([b["abnormal_probability"] for b in beats])
    if rapid:
        eligible=(pos>=BEFORE)&(pos+AFTER<=length)
        pos,prob=pos[eligible],prob[eligible]
        beats=[b for b,ok in zip(beats,eligible) if ok]
    row=dict(labels=labels,variants={"stream":dict(positions=pos,matches=match_peaks(refs,pos))})
    return metric(counts(row,"stream",prob,threshold)), [b["decision_delay_seconds"] for b in beats]


def replay(record,stream):
    stream.reset()
    path=ROOT/"datasets"/"mitdb"/record
    rec=wfdb.rdrecord(str(path))
    raw=resample_poly(np.asarray(rec.p_signal[:,:2],dtype=np.float32),25,72,axis=0)
    final,prelim,times=[],[],[]
    for start in range(0,len(raw),stream.fs):
        chunk=raw[start:start+stream.fs]
        t=time.perf_counter()
        events=stream.feed_samples(start,chunk[:,0],chunk[:,1],now=(start+len(chunk))/stream.fs)
        times.append(time.perf_counter()-t)
        for e in events:
            if e["type"]=="ecg":
                assert all(b["provisional"] is False for b in e["beats"])
                final.extend(e["beats"])
            elif e["type"]=="ecg_preliminary":
                assert e["alerts_enabled"] is False and e["provisional"] is True
                assert e["status"]!="UNAVAILABLE",e.get("reason")
                assert all(b["provisional"] and "abnormal" not in b for b in e["beats"])
                prelim.extend(e["beats"])
    ann=wfdb.rdann(str(path),"atr")
    refs,labels=np.asarray([(int(s),int(a in ABNORMAL)) for s,a in zip(ann.sample,ann.symbol) if a in NORMAL or a in ABNORMAL],dtype=np.int64).T
    length=int(np.ceil(len(raw)*FS/stream.fs)); eligible=(refs>=BEFORE)&(refs+AFTER<=length)
    refs,labels=refs[eligible],labels[eligible]
    fin,fin_delay=evaluate(final,refs,labels,length,stream.engine.ecg.bundle["threshold"])
    early,early_delay=evaluate(prelim,refs,labels,length,stream.rapid.bundle["threshold"],rapid=True)
    return fin,early,fin_delay,early_delay,times


def aggregate(per,ids):
    items=[per[r]["counts"] for r in sorted(ids)]
    return metric({k:sum(x[k] for x in items) for k in items[0]})


def main():
    warnings.filterwarnings("ignore",message="X does not have valid feature names.*")
    baseline=json.loads((OUT/"streaming_evaluation.json").read_text(encoding="utf-8"))
    rapid_report=json.loads((OUT/"rapid_evaluation.json").read_text(encoding="utf-8"))
    original_hash=hashlib.sha256((OUT/"ecg_candidate.joblib").read_bytes()).hexdigest()
    assert original_hash==rapid_report["confirmation_sha256"]
    stream=WristbandStream()
    assert stream.rapid is not None,stream.rapid_reason
    final,rapid,final_delays,rapid_delays,compute={},{},{},{},[]
    for record in sorted(TEST):
        f,r,fd,rd,elapsed=replay(record,stream)
        assert f["counts"]==baseline["records"][record]["counts"],f"Original final path regression on {record}"
        assert r["counts"]==rapid_report["per_record"][record]["counts"],f"Provisional replay mismatch on {record}"
        final[record]=f; rapid[record]=r; final_delays[record]=fd; rapid_delays[record]=rd; compute.extend(elapsed)
        print(f"{record}: final {f['strict_end_to_end_accuracy']:.2%} (unchanged), rapid {r['strict_end_to_end_accuracy']:.2%}, median delay {np.median(rd):.2f}s",flush=True)
    five=dict(confirmation=aggregate(final,COMPARISON),preliminary=aggregate(rapid,COMPARISON),
              confirmation_delay_seconds=timing(np.concatenate([final_delays[r] for r in sorted(COMPARISON)])),
              preliminary_delay_seconds=timing(np.concatenate([rapid_delays[r] for r in sorted(COMPARISON)])))
    seven=dict(confirmation=aggregate(final,TEST),preliminary=aggregate(rapid,TEST),
               confirmation_delay_seconds=timing(np.concatenate(list(final_delays.values()))),
               preliminary_delay_seconds=timing(np.concatenate(list(rapid_delays.values()))))
    out=dict(mode="RESEARCH_ONLY",confirmation_weights_sha256=original_hash,
             confirmation_counts_exactly_unchanged=True,preliminary_output_not_an_automatic_alert=True,
             historical_five_records=five,historical_seven_records=seven,
             packet_compute_seconds=timing(compute),confirmation_records=final,preliminary_records=rapid,
             note="Replay of historical MIT-BIH records, not physical hardware or clinical validation")
    (OUT/"dual_stream_evaluation.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(f"Combined five: final {five['confirmation']['strict_end_to_end_accuracy']:.2%}; rapid {five['preliminary']['strict_end_to_end_accuracy']:.2%}; delay {five['preliminary_delay_seconds']}",flush=True)
    print(f"Combined seven: final {seven['confirmation']['strict_end_to_end_accuracy']:.2%}; rapid {seven['preliminary']['strict_end_to_end_accuracy']:.2%}; delay {seven['preliminary_delay_seconds']}",flush=True)
    print("PASS: previous confirmation counts match on every record",flush=True)


if __name__=="__main__":
    main()
