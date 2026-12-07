"""Train ECG candidates on a fixed record-disjoint split; score only after selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import lightgbm as lgb
import numpy as np
from scipy.signal import resample_poly
import wfdb

from ecg_research_runtime import (
    NORMAL, ABNORMAL, FS, BEFORE, AFTER, FEATURE_VERSION, ROOT,
    prepare_record, beat_features, match_peaks,
)

# The seven-record benchmark used by the earlier Mazder1 experiment. These
# historical records are not a virgin external test, but no new candidate is
# fitted/selected on them. A separate validation group is fixed up front.
TEST = {"217", "222", "119", "220", "223", "230", "103"}
VALIDATION = {"104", "106", "118", "203", "208", "209", "232", "234"}
COMPARISON = {"217", "220", "223", "230", "103"}
DETECTORS = ("cardia_lead1", "cardia_lead2", "cardia_primary_consensus")
THRESHOLDS = np.linspace(.15, .85, 15)
OUT = ROOT / "models_v2" / "ecg_improvement"


def records(data_dir, ids, simulated, detector_names=DETECTORS):
    for name in sorted(ids):
        record = wfdb.rdrecord(str(data_dir / name))
        ann = wfdb.rdann(str(data_dir / name), "atr")
        native = np.asarray(record.p_signal[:, :2], dtype=np.float32)
        native_fs = int(record.fs)
        if simulated:
            if native_fs != 360:
                raise ValueError("125 Hz simulation expects 360 Hz input")
            raw = resample_poly(native, 25, 72, axis=0).astype(np.float32)
            fs = 125
        else:
            raw, fs = native, native_fs
        signal, morph, detectors = prepare_record(raw, fs)
        refs_with_labels = [(int(round(int(p) * FS/native_fs)), int(s in ABNORMAL))
                            for p, s in zip(ann.sample, ann.symbol) if s in NORMAL or s in ABNORMAL]
        refs = np.asarray([p for p,l in refs_with_labels], dtype=np.int64)
        labels = np.asarray([l for p,l in refs_with_labels], dtype=np.int64)
        eligible = (refs >= BEFORE) & (refs + AFTER <= len(signal))
        refs, labels = refs[eligible], labels[eligible]
        variants = {}
        for d in detector_names:
            positions = detectors[d]
            variants[d] = {"positions": positions, "features": beat_features(morph, positions),
                           "matches": match_peaks(refs, positions)}
        yield {"record": name, "refs": refs, "labels": labels, "variants": variants}


def training_data(rows):
    xs, ys, weights = [], [], []
    for row in rows:
        for detector in ("cardia_lead1", "cardia_lead2"):
            info = row["variants"][detector]
            pairs = list(info["matches"].items())
            if not pairs:
                continue
            a, b = np.asarray(pairs).T
            xs.append(info["features"][b]); ys.append(row["labels"][a])
            weights.append(np.full(len(a), 1/max(1, len(row["refs"])), dtype=np.float32))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    w /= np.mean(w)
    return x, y, w


def predictions(model, rows):
    output = {}
    for row in rows:
        output[row["record"]] = {}
        for d, info in row["variants"].items():
            x = info["features"]
            output[row["record"]][d] = model.predict_proba(x, num_threads=4)[:, 1] if len(x) else np.empty(0)
    return output


def counts(row, detector, prob, threshold):
    info = row["variants"][detector]
    pred = np.asarray(prob) >= threshold
    labels = row["labels"]
    m = info["matches"]
    if m:
        a,b = np.asarray(list(m.items())).T
    else:
        a,b = np.empty(0,dtype=int), np.empty(0,dtype=int)
    matched_true = labels[a]
    matched_pred = pred[b]
    extras = np.ones(len(pred), dtype=bool); extras[b] = False
    misses = np.ones(len(labels), dtype=bool); misses[a] = False
    return {"TN": int(np.sum((matched_true == 0) & ~matched_pred)),
            "TP": int(np.sum((matched_true == 1) & matched_pred)),
            "FP": int(np.sum((matched_true == 0) & matched_pred)),
            "FN": int(np.sum((matched_true == 1) & ~matched_pred)),
            "missed_normal": int(np.sum(misses & (labels == 0))),
            "missed_abnormal": int(np.sum(misses & (labels == 1))),
            "extra_normal": int(np.sum(extras & ~pred)),
            "extra_abnormal": int(np.sum(extras & pred)),
            "matched": int(len(a)), "references": int(len(labels)), "detections": int(len(pred))}


def metric(c):
    tp, tn, fp, fn = (c[k] for k in ("TP","TN","FP","FN"))
    ma,mn,ea,en = (c[k] for k in ("missed_abnormal","missed_normal","extra_abnormal","extra_normal"))
    divide = lambda a,b: a/b if b else 0.0
    precision = divide(tp,tp+fp+ea)
    sensitivity = divide(tp,tp+fn+ma)
    normal_precision = divide(tn,tn+fn+en)
    normal_recall = divide(tn,tn+fp+mn)
    f1 = lambda p,r: divide(2*p*r,p+r)
    return {
        "strict_end_to_end_accuracy": divide(tp+tn,c["references"]+ea+en),
        "legacy_alert_accuracy": divide(tp+tn+mn,c["references"]+ea),
        "abnormal_sensitivity": sensitivity,
        "abnormal_precision": precision,
        "normal_recall": normal_recall,
        "macro_f1_strict": (f1(precision,sensitivity)+f1(normal_precision,normal_recall))/2,
        "legacy_macro_f1": (f1(precision,sensitivity)+divide(2*(tn+mn),2*(tn+mn)+fp+ea+fn+ma))/2,
        "qrs_sensitivity": divide(c["matched"],c["references"]),
        "qrs_precision": divide(c["matched"],c["detections"]),
        "counts": c,
    }


def evaluate(rows, probs, detector, threshold):
    per = {r["record"]: counts(r,detector,probs[r["record"]][detector],threshold) for r in rows}
    total = {k:sum(v[k] for v in per.values()) for k in next(iter(per.values()))}
    return metric(total), {name: metric(c) for name,c in per.items()}


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "datasets" / "mitdb"
    all_ids = {p.stem for p in data_dir.glob("*.hea")}
    assert len(all_ids) == 48 and TEST <= all_ids and VALIDATION <= all_ids
    train_ids = all_ids - TEST - VALIDATION
    assert {"201", "202"} <= train_ids
    train_rows = []
    for row in records(data_dir, train_ids, True):
        train_rows.append(row)
        print("Prepared training record",row["record"],flush=True)
    x,y,w = training_data(train_rows)
    del train_rows
    validation = []
    for row in records(data_dir, VALIDATION, True):
        validation.append(row)
        print("Prepared validation record",row["record"],flush=True)
    best = None
    val_candidates = []
    for name,settings in (
        ("lgbm_regularized",dict(num_leaves=31,min_child_samples=50,n_estimators=350,reg_lambda=2.0)),
        ("lgbm_weighted",dict(num_leaves=63,min_child_samples=35,n_estimators=400,reg_lambda=2.0,scale_pos_weight=2.0)),
    ):
        model=lgb.LGBMClassifier(**settings,learning_rate=.055,subsample=.9,colsample_bytree=.8,
                                random_state=42,n_jobs=6,verbosity=-1)
        print("Fitting",name,"on",len(y),"detected labeled beats",flush=True)
        model.fit(x,y,sample_weight=w)
        vp = predictions(model,validation)
        local_best = None
        for d in DETECTORS:
            for t in THRESHOLDS:
                m,_=evaluate(validation,vp,d,float(t))
                rank=(m["macro_f1_strict"],m["strict_end_to_end_accuracy"],m["abnormal_sensitivity"])
                if local_best is None or rank > local_best[0]:
                    local_best=(rank,d,float(t),m)
                if best is None or rank > best[0]:
                    best=(rank,name,model,d,float(t),m)
        val_candidates.append({"name":name,"detector":local_best[1],"threshold":local_best[2],"metrics":local_best[3]})
        print("Validation best:",name,local_best[1],local_best[2],local_best[3]["macro_f1_strict"],flush=True)
    _,name,model,detector,threshold,vm=best
    bundle={"model":model,"feature_version":FEATURE_VERSION,"detector":detector,"threshold":threshold,
            "model_name":name,"train_records":sorted(train_ids),"validation_records":sorted(VALIDATION),
            "test_records":sorted(TEST)}
    joblib.dump(bundle, OUT/"ecg_candidate.joblib",compress=3)
    # Selection is finished. Only now access the fixed test records.
    tests=[]
    for row in records(data_dir,TEST,True):
        tests.append(row); print("Scored reserved test record",row["record"],flush=True)
    p=predictions(model,tests)
    test_metrics, per=evaluate(tests,p,detector,threshold)
    cmp_metrics,_=evaluate([r for r in tests if r["record"] in COMPARISON],p,detector,threshold)
    print("TEST",json.dumps(test_metrics),flush=True)
    print("COMPARISON 5",json.dumps(cmp_metrics),flush=True)
    result={"model":name,"detector":detector,"threshold":threshold,"feature_version":FEATURE_VERSION,
            "train_records":sorted(train_ids),"validation_records":sorted(VALIDATION),"test_records":sorted(TEST),
            "train_detected_examples":int(len(y)),"simulation":"360 Hz -> 125 Hz -> 360 Hz",
            "validation_candidates":val_candidates,"validation":vm,"test_7_records":test_metrics,
            "test_5_comparison_records":cmp_metrics,"per_record_test":per,
            "limitations":["Repeated historical MIT-BIH benchmark, not a virgin external test.",
                           "The feature extraction uses offline neighboring beats and requires buffered context for live use.",
                           "Accuracy is beat-level binary annotation agreement, not clinical diagnosis."]}
    (OUT/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


def external():
    bundle=joblib.load(OUT/"ecg_candidate.joblib")
    model,d,t=bundle["model"],bundle["detector"],bundle["threshold"]
    root=ROOT/"datasets"/"svdb_external"
    total=None; per={}
    for row in records(root,{f.stem for f in root.glob("*.hea")},False,(d,)):
        info=row["variants"][d]
        prob=model.predict_proba(info["features"],num_threads=4)[:,1] if len(info["positions"]) else np.empty(0)
        c=counts(row,d,prob,t); per[row["record"]]=metric(c)
        total=c.copy() if total is None else {k:total[k]+c[k] for k in c}
        print("External record",row["record"],flush=True)
    result={"records":len(per),"threshold":t,"detector":d,"metrics":metric(total),"per_record":per,
            "note":"No candidate parameters were selected using this external score. SVDB was examined in earlier project work."}
    (OUT/"external_evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("EXTERNAL",json.dumps(result["metrics"]),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    external() if args.external else train()
    print("Elapsed seconds",round(time.monotonic()-start,1),flush=True)
