"""Train the fixed V3 detector/dual classifiers; do not read the blind test set."""
from __future__ import annotations

import json,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import joblib
import lightgbm as lgb

from ecg_research_runtime import FS,match_peaks
from experiments_v3.ecg_v3 import CLASSES,prepare,features,rapid_morph
from experiments_v3.data_v3 import OUT,DEVICE_FS,partitions,load_signals,references,binary_counts,aggregate


def prepare_record(spec,detector,training):
    dataset,record=spec
    raw,native_fs=load_signals(dataset,record)
    sig,morph,det=prepare(raw,DEVICE_FS,wanted=(detector,))
    pos=det[detector]
    x=features(morph,pos,symmetric=True)
    xr=features(rapid_morph(sig),pos,rapid=True,symmetric=True)
    refs,labels,symbols=references(dataset,record,native_fs,len(sig))
    matches=match_peaks(refs,pos)
    if training:
        pairs=[(i,j) for i,j in matches.items() if labels[i]>=0]
        if not pairs: return spec,None
        a,b=np.asarray(pairs).T
        y=labels[a]
        # Deterministic normal subsampling keeps rare classes and limits RAM.
        normal=np.flatnonzero(y==0); abnormal=np.flatnonzero(y>0)
        rng=np.random.default_rng(int(record) if record.isdigit() else 42)
        if len(normal)>1100:normal=rng.choice(normal,1100,replace=False)
        keep=np.sort(np.r_[normal,abnormal]); b=b[keep]; y=y[keep]
        return spec,dict(x=x[b],xr=xr[b],y=y)
    return spec,dict(x=x,xr=xr,pos=pos,refs=refs,labels=labels)


def load(specs,detector,training):
    result=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(prepare_record,s,detector,training) for s in specs]
        for i,f in enumerate(as_completed(fs),1):
            spec,row=f.result()
            if row is not None:result.append((spec,row))
            if i%5==0 or i==len(fs):print('Prepared',i,'/',len(fs),'training' if training else 'validation',flush=True)
    return sorted(result,key=lambda r:r[0])


def threshold_selection(model,validation,key):
    ps=[model.predict_proba(r[key],num_threads=4)[:,1] if len(r['pos']) else np.empty(0) for _,r in validation]
    best=None
    for threshold in np.linspace(.10,.90,17):
        domains={}
        for (spec,r),p in zip(validation,ps):
            domains.setdefault(spec[0],[]).append(binary_counts(r['refs'],r['labels'],r['pos'],p,threshold))
        met={d:aggregate(cs) for d,cs in domains.items()}
        score=float(np.mean([v['macro_f1_strict'] for v in met.values()]))
        accuracy=float(np.mean([v['strict_end_to_end_accuracy'] for v in met.values()]))
        rank=(score,accuracy)
        if best is None or rank>best[0]:best=(rank,float(threshold),met)
    return best[1],best[2],best[0][0]


def fit_binary(x,y,w):
    model=lgb.LGBMClassifier(num_leaves=63,min_child_samples=45,n_estimators=240,learning_rate=.065,
        reg_lambda=2.0,subsample=.9,subsample_freq=1,colsample_bytree=.8,max_bin=127,
        scale_pos_weight=1.6,random_state=42,n_jobs=6,verbosity=-1)
    model.fit(x,(y>0).astype(int),sample_weight=w)
    return model


def main():
    t=time.perf_counter(); warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    selection=json.loads((OUT/'detector_selection.json').read_text(encoding='utf-8'))
    detector=selection['selected']; train_ids,val_ids,test_ids=partitions()
    print('Training records',len(train_ids),'validation',len(val_ids),'detector',detector,flush=True)
    training=load(train_ids,detector,True)
    domain_sizes={d:sum(s[0]==d for s,_ in training) for d in ('mitdb','svdb_external')}
    y=np.concatenate([r['y'] for _,r in training])
    w=np.concatenate([np.full(len(r['y']),1/(len(r['y'])*domain_sizes[s[0]]),dtype=np.float32) for s,r in training]); w/=w.mean()
    validation=load(val_ids,detector,False)
    bundles={}; reports={}
    for name,key in (('confirmation','x'),('rapid','xr')):
        x=np.concatenate([r[key] for _,r in training]); print('Fitting',name,x.shape,'classes',np.bincount(y),flush=True)
        model=fit_binary(x,y,w)
        threshold,metrics,rank=threshold_selection(model,validation,key)
        bundle=dict(model=model,detector=detector,threshold=threshold,symmetric=True,feature_version=3,mode=name,
            train_records=train_ids,validation_records=val_ids,historical_test_records=test_ids,
            label_groups=CLASSES,unknown_labels_excluded=True)
        if name=='confirmation':
            mask=y>0
            subtype=lgb.LGBMClassifier(num_leaves=31,n_estimators=130,learning_rate=.08,max_bin=127,
                min_child_samples=25,reg_lambda=2.,random_state=43,n_jobs=6,verbosity=-1,class_weight='balanced')
            subtype.fit(x[mask],y[mask],sample_weight=w[mask]); bundle['subtype_model']=subtype
            # Subtypes scored on matched abnormal reference beats, distinct from
            # full detector metrics and not a clinical diagnosis.
            subtype_total=np.zeros((5,5),dtype=int)
            for _,r in validation:
                selected=[(i,j) for i,j in match_peaks(r['refs'],r['pos']).items() if r['labels'][i]>0]
                if not selected:continue
                a,b=np.asarray(selected).T; pred=subtype.predict(r[key][b])
                for actual,p in zip(r['labels'][a],pred):subtype_total[int(actual),int(p)]+=1
            reports['subtype_matched_abnormal_confusion_validation']=subtype_total.tolist()
        joblib.dump(bundle,OUT/f'ecg_{name}_v3.joblib',compress=3)
        reports[name]=dict(threshold=threshold,validation=metrics,balanced_macro_f1=rank)
        print(name,'threshold',threshold,'validation',[(d,round(m['strict_end_to_end_accuracy']*100,2),round(m['abnormal_sensitivity']*100,2),round(m['abnormal_precision']*100,2)) for d,m in metrics.items()],flush=True)
        del x
    report=dict(detector=detector,mode='RESEARCH_EXPERIMENT_NOT_RELEASED',train_records=train_ids,validation_records=val_ids,
                historical_test_records=test_ids,blind_external_database='INCART',training_rows=int(len(y)),
                class_counts=dict(zip(CLASSES,np.bincount(y,minlength=5).tolist())),corrections=['! flutter waves removed','Q/? not training targets','paced separate from ectopy'],
                model_results=reports,seconds=time.perf_counter()-t)
    (OUT/'ecg_training_v3.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('V3 weights frozen; blind tests have not been read',flush=True)


if __name__=='__main__':main()
