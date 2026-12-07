"""Train only the provisional path on simulated 1-second device packets.

Uses the same fixed 33 train / 8 validation / 7 historical test records as the
confirmation model. Features in each packet are generated from received samples
only. The expert annotations are then used as training targets/scoring labels,
never as detector or inference inputs. Selection uses validation, not test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
from scipy.signal import resample_poly
import wfdb

from ecg_research_runtime import ROOT, FS, BEFORE, AFTER, NORMAL, ABNORMAL, match_peaks
from rapid_ecg_runtime import RapidBeatTracker, MODEL_PATH, RAPID_VERSION, WINDOW_SECONDS, MIN_SECONDS, UPDATE_SECONDS, RIGHT_GUARD
from train_ecg_improvement import TEST, VALIDATION, COMPARISON, metric, counts

OUT = MODEL_PATH.parent
DEVICE_FS = 125


def record_features(record_id):
    start_clock=time.perf_counter()
    path=ROOT/"datasets"/"mitdb"/record_id
    rec=wfdb.rdrecord(str(path))
    raw=resample_poly(np.asarray(rec.p_signal[:,:2],dtype=np.float32),25,72,axis=0)
    tracker=RapidBeatTracker()
    times,features,delays=[],[],[]
    for end in range(MIN_SECONDS*DEVICE_FS,len(raw)+1,UPDATE_SECONDS*DEVICE_FS):
        start=max(0,end-WINDOW_SECONDS*DEVICE_FS)
        t,x=tracker.extract(raw[start:end],DEVICE_FS,start)
        if len(t):
            times.append(t); features.append(x); delays.append(end/DEVICE_FS-t)
    positions=np.rint(np.concatenate(times)*FS).astype(np.int64)
    x=np.concatenate(features); delay=np.concatenate(delays)
    # Exactly the reference-eligible interval of the previous benchmark.
    # Faster tail decisions outside it are not part of its reported score.
    length=int(np.ceil(len(raw)*FS/DEVICE_FS))
    eligible=(positions>=BEFORE)&(positions+AFTER<=length)
    positions,x,delay=positions[eligible],x[eligible],delay[eligible]
    ann=wfdb.rdann(str(path),"atr")
    refs,labels=np.asarray([(int(s),int(label in ABNORMAL)) for s,label in zip(ann.sample,ann.symbol)
                            if label in NORMAL or label in ABNORMAL],dtype=np.int64).T
    eligible=(refs>=BEFORE)&(refs+AFTER<=length)
    refs,labels=refs[eligible],labels[eligible]
    result=dict(record=record_id,refs=refs,labels=labels,delays=delay,
                variants={"rapid":dict(positions=positions,features=x,matches=match_peaks(refs,positions))},
                wall_seconds=time.perf_counter()-start_clock)
    return result


def load_set(ids,workers):
    # Windows spawn supported; no annotations or features cross subsets.
    if workers==1:
        rows=[]
        for record in sorted(ids):
            r=record_features(record); rows.append(r)
            print(f"Prepared {record} in {r['wall_seconds']:.1f}s",flush=True)
        return rows
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(record_features,record):record for record in sorted(ids)}
        for f in as_completed(pending):
            r=f.result(); rows.append(r)
            print(f"Prepared {r['record']} in {r['wall_seconds']:.1f}s",flush=True)
    return sorted(rows,key=lambda r:r["record"])


def training_data(rows):
    xs,ys,ws=[],[],[]
    for r in rows:
        data=r["variants"]["rapid"]
        a,b=np.asarray(list(data["matches"].items())).T
        xs.append(data["features"][b]); ys.append(r["labels"][a])
        ws.append(np.full(len(a),1/len(r["refs"]),dtype=np.float32))
    w=np.concatenate(ws); w/=w.mean()
    return np.concatenate(xs),np.concatenate(ys),w


def evaluate(rows,model,threshold,probs=None):
    if probs is None:
        probs={r["record"]:model.predict_proba(r["variants"]["rapid"]["features"],num_threads=4)[:,1] for r in rows}
    per={r["record"]:counts(r,"rapid",probs[r["record"]],threshold) for r in rows}
    c={key:sum(p[key] for p in per.values()) for key in next(iter(per.values()))}
    return metric(c),{record:metric(x) for record,x in per.items()}


def timing(values):
    return {"median":float(np.median(values)),"p95":float(np.percentile(values,95)),"max":float(np.max(values))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    warnings.filterwarnings("ignore",message="X does not have valid feature names.*")
    old_model=OUT/"ecg_candidate.joblib"
    old_hash=hashlib.sha256(old_model.read_bytes()).hexdigest()
    all_ids={p.stem for p in (ROOT/"datasets"/"mitdb").glob("*.hea")}
    train_ids=all_ids-TEST-VALIDATION
    assert len(all_ids)==48 and len(train_ids)==33 and TEST.isdisjoint(VALIDATION)
    print("Preparing 33 training records (sequential packet replay)",flush=True)
    train=load_set(train_ids,args.workers)
    x,y,w=training_data(train)
    del train
    print(f"Training features: {x.shape}; validation: {len(VALIDATION)} records",flush=True)
    validation=load_set(VALIDATION,args.workers)
    best=None
    candidates=[]
    for name,settings in (
        ("lgbm_regularized",dict(num_leaves=31,min_child_samples=50,n_estimators=350,reg_lambda=2.0)),
        ("lgbm_weighted",dict(num_leaves=63,min_child_samples=35,n_estimators=400,reg_lambda=2.0,scale_pos_weight=2.0)),
    ):
        m=lgb.LGBMClassifier(**settings,learning_rate=.055,subsample=.9,colsample_bytree=.8,
                             random_state=42,n_jobs=6,verbosity=-1)
        print("Fitting",name,flush=True)
        m.fit(x,y,sample_weight=w)
        probs={r["record"]:m.predict_proba(r["variants"]["rapid"]["features"],num_threads=4)[:,1] for r in validation}
        local=None
        for threshold in np.linspace(.15,.85,15):
            result,_=evaluate(validation,m,float(threshold),probs)
            rank=(result["macro_f1_strict"],result["strict_end_to_end_accuracy"],result["abnormal_sensitivity"])
            cand=(rank,name,m,float(threshold),result)
            if local is None or rank>local[0]: local=cand
            if best is None or rank>best[0]: best=cand
        candidates.append(dict(model=name,threshold=local[3],validation=local[4]))
        print(f"Validation {name}: strict accuracy {local[4]['strict_end_to_end_accuracy']:.2%}, macro-F1 {local[4]['macro_f1_strict']:.2%}",flush=True)
    _,name,model,threshold,val=best
    bundle=dict(model=model,model_name=name,threshold=threshold,feature_version=RAPID_VERSION,
                train_records=sorted(train_ids),validation_records=sorted(VALIDATION),test_records=sorted(TEST),
                provisional_only=True)
    # Freeze the early model before accessing historical test data.
    joblib.dump(bundle,MODEL_PATH,compress=3)
    print(f"Selected {name}, threshold {threshold:.2f}; testing frozen rapid path",flush=True)
    tests=load_set(TEST,args.workers)
    all_test,per=evaluate(tests,model,threshold)
    five,five_per=evaluate([r for r in tests if r["record"] in COMPARISON],model,threshold)
    delays=np.concatenate([r["delays"] for r in tests]); delay5=np.concatenate([r["delays"] for r in tests if r["record"] in COMPARISON])
    assert hashlib.sha256(old_model.read_bytes()).hexdigest()==old_hash,"Confirmation model changed"
    report=dict(mode="RESEARCH_ONLY",provisional_only=True,feature_version=RAPID_VERSION,
                train_records=sorted(train_ids),validation_records=sorted(VALIDATION),test_records=sorted(TEST),
                selected_model=name,threshold=threshold,validation=val,validation_candidates=candidates,
                device_fs=DEVICE_FS,window_seconds=WINDOW_SECONDS,update_seconds=UPDATE_SECONDS,
                right_guard_seconds=RIGHT_GUARD/FS,following_beats_used=0,
                historical_five_records=five,historical_seven_records=all_test,per_record=per,
                latency_five_seconds=timing(delay5),latency_seven_seconds=timing(delays),
                confirmation_sha256=old_hash,
                note="Frozen rapid classifier, output provisional only; actual sensor and clinical performance not established.")
    (OUT/"rapid_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Five record accuracy {five['strict_end_to_end_accuracy']:.2%}; seven {all_test['strict_end_to_end_accuracy']:.2%}; delay {timing(delays)}",flush=True)


if __name__=="__main__":
    main()
