"""Re-score the historical frozen ensemble with explicit detection failures."""
from __future__ import annotations

import json
import numpy as np
import wfdb
from scipy.signal import resample_poly

from ecg_research_runtime import ROOT, LegacyFusionTCN, NORMAL, ABNORMAL, BEFORE, AFTER, FS, match_peaks
from train_ecg_improvement import OUT, TEST, COMPARISON, counts, metric


def main():
    model = LegacyFusionTCN()
    totals = {name: [] for name in ("test_7_records", "test_5_comparison_records")}
    per = {}
    for record_id in sorted(TEST):
        path = ROOT / "datasets" / "mitdb" / record_id
        rec = wfdb.rdrecord(str(path)); ann = wfdb.rdann(str(path),"atr")
        raw = np.asarray(rec.p_signal[:, :2],dtype=np.float32)
        native125 = resample_poly(raw,25,72,axis=0).astype(np.float32)
        simulated = resample_poly(native125,72,25,axis=0).astype(np.float32)
        if len(simulated) < len(raw):
            simulated = np.pad(simulated,((0,len(raw)-len(simulated)),(0,0)),mode="edge")
        else:
            simulated=simulated[:len(raw)]
        times, prob, _ = model.predict(simulated,360)
        pos=np.rint(times*FS).astype(np.int64)
        pairs=[(int(p),int(s in ABNORMAL)) for p,s in zip(ann.sample,ann.symbol) if s in NORMAL or s in ABNORMAL]
        refs=np.asarray([p for p,l in pairs],dtype=np.int64); labels=np.asarray([l for p,l in pairs],dtype=np.int64)
        eligible=(refs>=BEFORE)&(refs+AFTER<=len(raw)); refs,labels=refs[eligible],labels[eligible]
        row={"labels":labels,"variants":{"legacy":{"positions":pos,"matches":match_peaks(refs,pos)}}}
        c=counts(row,"legacy",prob,.5); per[record_id]=metric(c)
        totals["test_7_records"].append(c)
        if record_id in COMPARISON:
            totals["test_5_comparison_records"].append(c)
        print("Legacy record",record_id,"strict accuracy",per[record_id]["strict_end_to_end_accuracy"],flush=True)
    report={key:metric({k:sum(v[k] for v in values) for k in values[0]}) for key,values in totals.items()}
    report["per_record"]=per
    report["limitation"]="Upstream training code uses these records as validation, so this is a historical comparison, not independent checkpoint validation."
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"legacy_corrected_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("LEGACY",json.dumps({k:report[k] for k in totals}),flush=True)


if __name__=="__main__":
    main()
