"""Replay V3 on the same historical ECG packets used to score V2."""
from __future__ import annotations
import json,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from ecg_research_runtime import FS,BEFORE,AFTER
from experiments_v3.data_v3 import OUT,DEVICE_FS,partitions,load_signals,references,binary_counts,aggregate
from experiments_v3.wristband_v3 import WristbandV3
from train_ecg_improvement import COMPARISON


def timing(x):
    return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x))) if len(x) else {}


def score(beats,refs,classes,length,threshold,early):
    pos=np.rint(np.asarray([b['time_seconds'] for b in beats])*FS).astype(np.int64)
    assert np.all(np.diff(pos)>0)
    prob=np.asarray([b['abnormal_probability'] for b in beats]); delay=np.asarray([b['decision_delay_seconds'] for b in beats])
    if early:
        keep=(pos>=BEFORE)&(pos+AFTER<=length);pos,prob,delay=pos[keep],prob[keep],delay[keep]
    return binary_counts(refs,classes,pos,prob,threshold),delay


def one(spec):
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*'); start=time.perf_counter()
    s=WristbandV3(); raw,native_fs=load_signals(*spec); fin=[];early=[];runtime=[]; resolutions={};unavailable={}
    for i in range(0,len(raw),DEVICE_FS):
        part=raw[i:i+DEVICE_FS]; t0=time.perf_counter()
        events=s.feed_samples(i,part[:,0],part[:,1],now=(i+len(part))/DEVICE_FS)
        runtime.append(time.perf_counter()-t0)
        for e in events:
            if e['type']=='ecg':fin.extend(e['beats'])
            if e['type']=='ecg_preliminary':
                assert not e['alerts_enabled'];early.extend(e['beats'])
            if e['type']=='ecg_preliminary_resolution':resolutions[e['status']]=resolutions.get(e['status'],0)+1
            if e['type'] in ('ecg','ecg_preliminary') and e['status']=='UNAVAILABLE':unavailable[e['type']]=unavailable.get(e['type'],0)+1
    length=int(np.ceil(len(raw)*FS/DEVICE_FS)); refs,y,_=references(*spec,native_fs,length)
    a,fd=score(fin,refs,y,length,s.engine.ecg.bundle['threshold'],False)
    b,rd=score(early,refs,y,length,s.rapid.bundle['threshold'],True)
    return spec,dict(confirmation=a,rapid=b,fd=fd,rd=rd,compute=np.asarray(runtime),resolutions=resolutions,unavailable=unavailable,
                     wall_seconds=time.perf_counter()-start)


def summary(rows):
    return dict(confirmation=aggregate([r['confirmation'] for _,r in rows]),rapid=aggregate([r['rapid'] for _,r in rows]),
                confirmation_delay_seconds=timing(np.concatenate([r['fd'] for _,r in rows])),
                rapid_delay_seconds=timing(np.concatenate([r['rd'] for _,r in rows])),
                packet_compute_seconds=timing(np.concatenate([r['compute'] for _,r in rows])))


def main():
    _,_,test=partitions(); rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending=[pool.submit(one,s) for s in test]
        for f in as_completed(pending):
            spec,r=f.result(); rows.append((spec,r)); a=aggregate([r['confirmation']]);b=aggregate([r['rapid']]);
            print(spec[1],'final',round(a['strict_end_to_end_accuracy']*100,2),'rapid',round(b['strict_end_to_end_accuracy']*100,2),'wall',round(r['wall_seconds'],1),flush=True)
    five=summary([r for r in rows if r[0][1] in COMPARISON]); seven=summary(rows)
    report=dict(mode='RESEARCH_EXPERIMENT_NOT_RELEASED',historical_five=five,historical_seven=seven,
                per_record={s[1]:{**{k:v for k,v in r.items() if k not in ('fd','rd','compute')},
                           'confirmation_delay':timing(r['fd']),'rapid_delay':timing(r['rd']),'compute':timing(r['compute'])} for s,r in rows},
                note='Same one-second packets and reference definition as historical V2 (no unknown labels in this set).')
    (OUT/'streaming_evaluation_v3.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('V3 five',[(k,round(five[k]['strict_end_to_end_accuracy']*100,2)) for k in ('confirmation','rapid')],five['rapid_delay_seconds'],flush=True)
    print('V3 seven',[(k,round(seven[k]['strict_end_to_end_accuracy']*100,2)) for k in ('confirmation','rapid')],flush=True)


if __name__=='__main__':main()
