"""Select the dual-lead QRS detector from development validation data only."""
from __future__ import annotations
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from ecg_research_runtime import FS, AFTER, detector_options, match_peaks
from experiments_v3.ecg_v3 import DETECTORS, prepare, resample
from experiments_v3.data_v3 import OUT,DEVICE_FS,partitions,load_signals,references


def one(spec):
    dataset,record=spec
    raw,native_fs=load_signals(dataset,record)
    per={}
    # Three deterministic 60-second windows per record in addition to the
    # entire signal. Gives rolling-window behavior a vote in detector choice.
    slices=[(0,len(raw))]
    for fraction in (.2,.5,.8):
        end=int(len(raw)*fraction)//DEVICE_FS*DEVICE_FS
        slices.append((max(0,end-60*DEVICE_FS),end))
    for index,(start,end) in enumerate(slices):
        sig,_,d=prepare(raw[start:end],DEVICE_FS)
        d['v2_primary']=detector_options(sig)['cardia_primary_consensus']
        offset=round(start*FS/DEVICE_FS)
        refs,_,_=references(dataset,record,native_fs,offset+len(sig),start360=offset,end360=offset+len(sig))
        key='whole' if index==0 else 'windows'
        for name,p in d.items():
            m=len(match_peaks(refs,p)); counts=per.setdefault(name,{}).setdefault(key,[0,0,0])
            counts[0]+=m; counts[1]+=len(refs); counts[2]+=len(p)
    return spec,per


def metrics(c):
    matched,ref,det=c
    divide=lambda a,b:a/b if b else 0.
    se,ppv=divide(matched,ref),divide(matched,det)
    return dict(sensitivity=se,precision=ppv,f1=divide(2*se*ppv,se+ppv),matched=matched,references=ref,detections=det)


def main():
    t=time.perf_counter(); _,val,_=partitions(); rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending=[pool.submit(one,s) for s in val]
        for f in as_completed(pending):
            spec,per=f.result(); rows.append((spec,per)); print('Validation detector',*spec,flush=True)
    summary={}
    for name in (*DETECTORS,'v2_primary'):
        detail={}
        for dataset in ('mitdb','svdb_external'):
            for mode in ('whole','windows'):
                c=np.sum([v[name][mode] for spec,v in rows if spec[0]==dataset],axis=0).astype(int).tolist()
                detail[dataset+'_'+mode]=metrics(c)
        score=float(np.mean([v['f1'] for v in detail.values()]))
        summary[name]=dict(score=score,metrics=detail)
        print(name,round(score*100,2),{k:round(v['f1']*100,2) for k,v in detail.items()},flush=True)
    selected=max(DETECTORS,key=lambda n:summary[n]['score'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'detector_selection.json').write_text(json.dumps(dict(selected=selected,validation_records=val,candidates=summary,
        selection='equal macro F1 over MIT/SVDB and whole/window detection',seconds=time.perf_counter()-t),indent=2),encoding='utf-8')
    print('SELECTED',selected,flush=True)


if __name__=='__main__':main()
