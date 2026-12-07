"""Frozen comparison of V2 and V3 on historical, new and noise datasets."""
from __future__ import annotations
import argparse,json,warnings,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import joblib

from ecg_research_runtime import ROOT,FS,prepare_record,beat_features,match_peaks
from experiments_v3.ecg_v3 import prepare,features,rapid_morph,CLASSES
from experiments_v3.data_v3 import OUT,DEVICE_FS,partitions,load_signals,references,binary_counts,aggregate,data_path
from train_ecg_improvement import COMPARISON

_models=None


def models():
    global _models
    if _models is None:
        _models={
            'v2':joblib.load(ROOT/'models_v2'/'ecg_improvement'/'ecg_candidate.joblib'),
            'v3':joblib.load(OUT/'ecg_confirmation_v3.joblib'),
            'v3_rapid_offline':joblib.load(OUT/'ecg_rapid_v3.joblib')}
    return _models


def evaluate_one(spec):
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    dataset,record=spec; raw,native_fs=load_signals(dataset,record); m=models()
    sig,morph,d=prepare_record(raw,DEVICE_FS); old=m['v2']; p2=d[old['detector']]
    x=beat_features(morph,p2); prob2=old['model'].predict_proba(x,num_threads=2)[:,1] if len(p2) else np.empty(0)
    sig3,morph3,det3=prepare(raw,DEVICE_FS,wanted=(m['v3']['detector'],)); p3=det3[m['v3']['detector']]
    x3=features(morph3,p3,symmetric=True); xr=features(rapid_morph(sig3),p3,rapid=True,symmetric=True)
    prob3=m['v3']['model'].predict_proba(x3,num_threads=2)[:,1] if len(p3) else np.empty(0)
    probr=m['v3_rapid_offline']['model'].predict_proba(xr,num_threads=2)[:,1] if len(p3) else np.empty(0)
    # No label is read until all three predictions are frozen for this record.
    refs,classes,_=references(dataset,record,native_fs,len(sig))
    result={name:binary_counts(refs,classes,p,q,m[name]['threshold']) for name,p,q in (
        ('v2',p2,prob2),('v3',p3,prob3),('v3_rapid_offline',p3,probr))}
    subtype=np.zeros((len(CLASSES),len(CLASSES)),dtype=int)
    selected=[(i,j) for i,j in match_peaks(refs,p3).items() if classes[i]>=0]
    if selected:
        a,b=np.asarray(selected).T; predicted=np.zeros(len(a),dtype=int)
        mask=prob3[b]>=m['v3']['threshold'];
        if np.any(mask):predicted[mask]=m['v3']['subtype_model'].predict(x3[b[mask]])
        for actual,pred in zip(classes[a],predicted):subtype[actual,pred]+=1
    return spec,result,subtype.tolist(),int(np.sum(classes<0))


def summarize(rows):
    names=('v2','v3','v3_rapid_offline')
    return {name:aggregate([r[1][name] for r in rows]) for name in names}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=3);p.add_argument('--include-noise',action='store_true')
    args=p.parse_args(); t=time.perf_counter(); _,_,test=partitions()
    incart=sorted(f.stem for f in data_path('incartdb').glob('*.hea'))
    if len(incart)!=75:raise ValueError('Full INCART database required for blind test')
    specs=test+[('incartdb',r) for r in incart]
    if args.include_noise:
        noise=sorted(f.stem for f in data_path('nstdb').glob('*.hea') if f.stem.startswith(('118e','119e')))
        if len(noise)!=12:raise ValueError('Expected 12 annotated NSTDB noise records')
        specs += [('nstdb',r) for r in noise]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate_one,s) for s in specs]
        for i,f in enumerate(as_completed(futures),1):
            r=f.result();rows.append(r)
            if i%5==0 or i==len(futures):print('Compared',i,'/',len(futures),flush=True)
    chosen5=[r for r in rows if r[0][0]=='mitdb' and r[0][1] in COMPARISON]
    chosen7=[r for r in rows if r[0][0]=='mitdb']; ext=[r for r in rows if r[0][0]=='incartdb']; noise=[r for r in rows if r[0][0]=='nstdb']
    report=dict(mode='RESEARCH_EXPERIMENT_NOT_RELEASED',historical_five=summarize(chosen5),historical_seven=summarize(chosen7),blind_incart=summarize(ext),
                blind_records=len(ext),unknown_reference_excluded=sum(r[3] for r in ext),
                subtype_matched_confusion_incart=np.sum([r[2] for r in ext],axis=0).tolist(),subtype_class_order=CLASSES,
                per_record={r[0][0]+'/'+r[0][1]:r[1] for r in rows},seconds=time.perf_counter()-t,
                note='Both versions scored against same corrected binary labels, 125 Hz simulation. Rapid here is offline feature assessment, not streaming accuracy.')
    if noise:
        report['noise_stress']=summarize(noise)
        report['noise_by_snr']={level:summarize([r for r in noise if r[0][1].endswith(level)]) for level in ('24','18','12','06','00','_6')}
    (OUT/'ecg_evaluation_v3.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for name in ('historical_five','historical_seven','blind_incart','noise_stress'):
        if name in report: print(name,[(k,round(v['strict_end_to_end_accuracy']*100,2),round(v['abnormal_sensitivity']*100,2),round(v['abnormal_precision']*100,2)) for k,v in report[name].items()],flush=True)


if __name__=='__main__':main()
