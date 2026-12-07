"""Fit improved absolute and reference-assisted BP models on development subjects.

The original V3 development split is reused; neither the historical AAMI test
nor the new CalFree holdout contributes training or tuning labels.
"""
from __future__ import annotations
import argparse,hashlib,json,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import h5py,joblib,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from smart_wristband_v2 import extract_vital_features,_regression_metrics
from experiments_v3.data_v3 import DATA,OUT as V3_OUT
from experiments_bp_v4.bp_v4_runtime import OUT,FEATURE_VERSION,V3_COLS,features,pair_matrix,predict_base,predict_calibrated

P=DATA/'pulsedb_v3'
DEV=P/'VitalDB_CalBased_Test_Subset.mat'
HISTORICAL_TEST=P/'VitalDB_AAMI_Test_Subset.mat'
BLIND_TEST=P/'VitalDB_CalFree_Test_Subset.mat'
META={'SBP','DBP','subject','segment'}


def subject_at(h,indices):
    refs=h['Subset/Subject'][()].reshape(-1)
    return {int(i):''.join(chr(int(x)) for x in h[refs[i]][()].reshape(-1)) for i in indices}


def extract_chunk(path,indices,subject_map,include_old=False):
    new=[];old=[]
    with h5py.File(path,'r') as h:
        s=h['Subset'];sig=s['Signals'];sbp=s['SBP'][()].reshape(-1);dbp=s['DBP'][()].reshape(-1)
        for i in indices:
            i=int(i); y=dict(SBP=float(sbp[i]),DBP=float(dbp[i]),subject=str(subject_map[i]),segment=i)
            if not np.isfinite([y['SBP'],y['DBP']]).all() or not y['SBP']>y['DBP']>0:continue
            wave=sig[-1000:,:2,i];ecg,ppg=wave[:,0],wave[:,1]
            try:
                f=features(ecg,ppg,125);new.append({**{k:(v if np.isfinite(v) else np.nan) for k,v in f.items()},**y})
            except ValueError:pass
            if include_old:
                try:old.append({**extract_vital_features(ecg,ppg,125),**y})
                except ValueError:pass
    return new,old


def extract(path,ids,subject_map,workers,cache_name,include_old=False):
    ids=sorted(map(int,ids));chunks=[ids[i:i+512] for i in range(0,len(ids),512)]
    signature=hashlib.sha256(json.dumps([str(path.name),path.stat().st_size,path.stat().st_mtime_ns,FEATURE_VERSION,ids,include_old]).encode()).hexdigest()[:16]
    cache=OUT/'cache'/f'{cache_name}_{signature}';cache.mkdir(parents=True,exist_ok=True)
    new=[];old=[];done=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks={}
        for k,chunk in enumerate(chunks):
            cp=cache/f'{k:04d}.joblib'
            if cp.is_file():
                n,o=joblib.load(cp);new.extend(n);old.extend(o);done+=len(chunk)
            else:tasks[pool.submit(extract_chunk,path,chunk,{i:subject_map[i] for i in chunk},include_old)]=(cp,len(chunk))
        if done:print('Reused cached windows',done,'/',len(ids),cache_name,flush=True)
        for f in as_completed(tasks):
            cp,nrows=tasks[f];n,o=f.result();joblib.dump((n,o),cp,compress=1);new.extend(n);old.extend(o);done+=nrows
            print('Extracted',done,'/',len(ids),cache_name,flush=True)
    return pd.DataFrame(new).sort_values('segment').reset_index(drop=True),pd.DataFrame(old)


def dev_indices():
    b=joblib.load(V3_OUT/'bp_v3.joblib');train=set(b['training_subjects']);val=set(b['validation_subjects'])
    old=joblib.load(V3_OUT/'bp_development_features_v3.joblib')['frame']
    mapping=dict(zip(map(int,old.segment),map(str,old.subject)))
    rng=np.random.default_rng(20261207)
    with h5py.File(DEV,'r') as h:
        n=h['Subset/Signals'].shape[2];remaining=np.asarray(sorted(set(range(n))-set(mapping)),dtype=int)
        extra=np.sort(rng.choice(remaining,min(18000,len(remaining)),replace=False));mapping.update(subject_at(h,extra))
    by={}
    for i,s in mapping.items():
        if s in train|val:by.setdefault(s,[]).append(i)
    chosen=[]
    for s in sorted(by):
        i=np.asarray(sorted(by[s]),dtype=int)
        if len(i)>16:i=rng.choice(i,16,replace=False)
        chosen+=i.tolist()
    assert not(train&val) and all(mapping[i] in train|val for i in chosen)
    return chosen,{i:mapping[i] for i in chosen},train,val


def subject_weights(subjects):
    s=pd.Series(subjects);w=s.map(1/s.value_counts()).to_numpy(copy=True); return w/w.mean()


def pressure_bins(y,target):
    bounds=np.asarray([90,110,130,150,170] if target=='SBP' else [50,65,80,95,110])
    return np.digitize(y,bounds)


def balanced_weight(y,target):
    groups=pressure_bins(y,target);_,counts=np.unique(groups,return_counts=True); lookup={g:c for g,c in zip(np.unique(groups),counts)}
    w=np.asarray([np.sqrt(len(y)/len(counts)/lookup[g]) for g in groups]);return np.clip(w,.5,3)


def score(y,p,target):
    y,p=np.asarray(y),np.asarray(p);err=np.abs(y-p);groups=pressure_bins(y,target)
    macro=float(np.mean([np.mean(err[groups==g]) for g in np.unique(groups) if np.sum(groups==g)>=3]))
    mae=float(np.mean(err));return .8*mae+.2*macro,mae,macro


def fit_base(x,y,subjects,xv,yv,target):
    w=subject_weights(subjects)
    candidates={'hist':HistGradientBoostingRegressor(max_iter=300,learning_rate=.055,max_leaf_nodes=31,l2_regularization=3.,random_state=42),
                'lgb':lgb.LGBMRegressor(n_estimators=260,num_leaves=31,learning_rate=.06,max_bin=127,min_child_samples=35,
                    reg_lambda=4.,subsample=.85,subsample_freq=1,colsample_bytree=.8,n_jobs=6,random_state=42,verbosity=-1),
                'balanced':lgb.LGBMRegressor(n_estimators=260,num_leaves=31,learning_rate=.06,max_bin=127,min_child_samples=35,
                    reg_lambda=4.,subsample=.85,subsample_freq=1,colsample_bytree=.8,n_jobs=6,random_state=43,verbosity=-1)}
    preds={};reports={}
    for name,m in candidates.items():
        m.fit(x,y,sample_weight=w*(balanced_weight(y,target) if name=='balanced' else 1))
        p=m.predict(xv);preds[name]=p;reports[name]=dict(score=score(yv,p,target)[0],MAE=score(yv,p,target)[1],range_macro_MAE=score(yv,p,target)[2])
        print('Base',target,name,'validation MAE',round(reports[name]['MAE'],2),flush=True)
    choices=[{k:1.} for k in candidates]+[{'hist':.5,'lgb':.5},{'hist':.5,'balanced':.5},{'lgb':.5,'balanced':.5},{k:1/3 for k in candidates}]
    best=min(choices,key=lambda blend:score(yv,sum(preds[k]*v for k,v in blend.items()),target)[0]);p=sum(preds[k]*v for k,v in best.items())
    return dict(models=candidates,blend=best),dict(candidates=reports,selected_blend=best,validation=_regression_metrics(yv,p),range_macro_MAE=score(yv,p,target)[2])


def training_pairs(frame,x,rng):
    now=[];ref=[]
    for _,g in frame.groupby('subject',sort=True):
        ids=g.index.to_numpy(dtype=int)
        if len(ids)<2:continue
        for i in ids:
            other=ids[ids!=i]; selected=rng.choice(other,min(3,len(other)),replace=False)
            now.extend([int(i)]*len(selected));ref.extend(map(int,selected))
    a,b=np.asarray(now,dtype=int),np.asarray(ref,dtype=int)
    return a,b,pair_matrix(x[a],x[b],frame[['SBP','DBP']].to_numpy(dtype=np.float32)[b])


def fixed_reference_pairs(frame):
    # Every subject's first available segment ID is a simulated reference;
    # its target is intentionally supplied and is never included in scoring.
    # No claim is made that the published subset preserves cuff chronology.
    a=[];b=[]
    for _,g in frame.sort_values('segment').groupby('subject',sort=True):
        ids=g.index.to_numpy(dtype=int)
        if len(ids)<2:continue
        a.extend(ids[1:]);b.extend([ids[0]]*(len(ids)-1))
    return np.asarray(a,dtype=int),np.asarray(b,dtype=int)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*');t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    ids,mapping,tr,va=dev_indices();print('Development selected',len(ids),'segments',len(tr),'train subjects',len(va),'validation subjects',flush=True)
    frame,_=extract(DEV,ids,mapping,args.workers,'development');
    train=frame[frame.subject.isin(tr)].reset_index(drop=True);val=frame[frame.subject.isin(va)].reset_index(drop=True)
    cols=[c for c in frame.columns if c not in META]
    x=train[cols].to_numpy(dtype=np.float32);xv=val[cols].to_numpy(dtype=np.float32)
    bundle=dict(model='bp_v4',feature_version=FEATURE_VERSION,features=cols,fs=125,window_seconds=8,
                train_subjects=sorted(tr),validation_subjects=sorted(va),base={},calibration={})
    report=dict(mode='RESEARCH_EXPERIMENT',train_subjects=len(tr),validation_subjects=len(va),train_rows=len(train),validation_rows=len(val),
                selected_dev=len(ids),valid_dev=len(frame),feature_count=len(cols),base={},calibration={})
    for target in ('SBP','DBP'):
        b,r=fit_base(x,train[target].to_numpy(),train.subject,xv,val[target].to_numpy(),target);bundle['base'][target]=b;report['base'][target]=r
    a,b,pairs=training_pairs(train,x,np.random.default_rng(7));av,bv=fixed_reference_pairs(val)
    ref_bp=val[['SBP','DBP']].to_numpy(dtype=np.float32)[bv];xvp=pair_matrix(xv[av],xv[bv],ref_bp)
    pair_weights=subject_weights(train.subject.to_numpy()[a]);print('Training calibration pairs',len(pairs),'validation',len(av),flush=True)
    for j,target in enumerate(('SBP','DBP')):
        y=train[target].to_numpy()[a];yv=val[target].to_numpy()[av]
        m=lgb.LGBMRegressor(n_estimators=270,num_leaves=31,learning_rate=.065,max_bin=127,min_child_samples=50,
             reg_lambda=4.,subsample=.85,subsample_freq=1,colsample_bytree=.75,n_jobs=6,random_state=77,verbosity=-1)
        m.fit(pairs,y,sample_weight=pair_weights);pred=m.predict(xvp)
        base=predict_base(bundle,xv[av],target);reference=predict_base(bundle,xv[bv],target);delta=ref_bp[:,j]-reference
        options=[]
        for offset in (0.,.2,.4,.6,.8,1.):
            for blend in (0.,.25,.5,.75,1.):
                p=blend*pred+(1-blend)*(base+offset*delta);options.append((score(yv,p,target)[0],offset,blend,p))
        _,offset,blend,best=min(options,key=lambda t:t[0]);bundle['calibration'][target]=dict(model=m,offset_weight=offset,blend_pair=blend)
        report['calibration'][target]=dict(offset_weight=offset,blend_pair=blend,uncalibrated_validation=_regression_metrics(yv,base),
                classic_offset_validation=_regression_metrics(yv,base+delta),reference_assisted_validation=_regression_metrics(yv,best))
        print('Calibration',target,'uncal',round(np.mean(np.abs(yv-base)),2),'new',round(np.mean(np.abs(yv-best)),2),'offset',offset,'pair',blend,flush=True)
    joblib.dump(bundle,OUT/'bp_v4.joblib',compress=3);report['seconds']=time.perf_counter()-t
    (OUT/'training_report_v4.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('V4 frozen. No AAMI or CalFree targets were inspected by training.',flush=True)


if __name__=='__main__':main()
