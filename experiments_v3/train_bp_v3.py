"""Subject-disjoint BP comparison on published PulseDB VitalDB subsets.

Repurposes the author's CalBased subset as this project's development pool;
the small AAMI subset remains a blind, subject-disjoint final test. The
published SBP/DBP labels are targets only, never input features.
"""
from __future__ import annotations
import json,time,warnings
import numpy as np
import pandas as pd
import h5py,joblib,lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from smart_wristband_v2 import extract_vital_features,_regression_metrics
from experiments_v3.bp_v3 import features,window
from experiments_v3.data_v3 import DATA,OUT

P=DATA/'pulsedb_v3'
DEV=P/'VitalDB_CalBased_Test_Subset.mat'
TEST=P/'VitalDB_AAMI_Test_Subset.mat'


def subjects(h):
    refs=h['Subset/Subject'][()].reshape(-1)
    # MATLAB stores each cell as an object reference. Looking up its pathname
    # is very expensive in large #refs# groups; dereference the value directly.
    return np.asarray([''.join(chr(int(x)) for x in h[ref][()].reshape(-1)) for ref in refs])


def collect(path,ids,include_old=False,subject_map=None):
    rows=[]; old=[]; attempted=0
    with h5py.File(path,'r') as h:
        s=h['Subset']; sig=s['Signals']; sbp=s['SBP'][()].reshape(-1); dbp=s['DBP'][()].reshape(-1)
        assert sig.shape[:2]==(1250,3)
        if subject_map is None:subject_map=dict(enumerate(subjects(h)))
        ids=np.asarray(sorted(ids),dtype=int)
        for start in range(0,len(ids),128):
            chosen=ids[start:start+128]
            for i in chosen:
                # HDF5 stores pairs of consecutive segments as chunks. Direct
                # slice reads avoid high-cost scattered fancy selection.
                data=sig[-1000:,:2,int(i)]; attempted+=1; ecg,ppg=data[:,0],data[:,1]
                # Order is documented by PulseDB's Generate_Subsets.m:
                # ECG_F, PPG_F, ABP_Raw. The third channel never enters features.
                y=dict(SBP=float(sbp[i]),DBP=float(dbp[i]),subject=str(subject_map[int(i)]),segment=int(i))
                if not np.isfinite([y['SBP'],y['DBP']]).all() or not y['SBP']>y['DBP']>0:continue
                try:rows.append({**features(ecg,ppg),**y})
                except ValueError:pass
                if include_old:
                    try:old.append({**extract_vital_features(ecg,ppg,125),**y})
                    except ValueError:pass
            if attempted%1024==0:print('BP processed',attempted,'/',len(ids),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(old),attempted


def main():
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*'); t=time.perf_counter()
    # Read subject identities only, before any test waveform or target values.
    with h5py.File(TEST,'r') as h: test_subjects=set(subjects(h))
    rng=np.random.default_rng(42)
    # A fixed random development pool limits runtime while retaining broad
    # subject diversity. Decode every selected segment's actual subject ID.
    with h5py.File(DEV,'r') as h:
        refs=h['Subset/Subject'][()].reshape(-1)
        pool=np.sort(rng.choice(len(refs),min(len(refs),18000),replace=False))
        raw_dev_subjects=np.asarray([''.join(chr(int(x)) for x in h[refs[i]][()].reshape(-1)) for i in pool])
    dev_subjects=sorted(set(raw_dev_subjects)-test_subjects)
    rng.shuffle(dev_subjects)
    val_ids=set(dev_subjects[:max(1,len(dev_subjects)//5)]); train_ids=set(dev_subjects)-val_ids
    assert train_ids and not(train_ids&val_ids or train_ids&test_subjects or val_ids&test_subjects)
    chosen=[]
    for subject in dev_subjects:
        idx=np.flatnonzero(raw_dev_subjects==subject)
        if len(idx)>10:idx=rng.choice(idx,10,replace=False)
        chosen.extend(pool[idx].tolist())
    print('BP development train subjects',len(train_ids),'validation',len(val_ids),'blind',len(test_subjects),'segments sampled',len(chosen),flush=True)
    subject_map=dict(zip(map(int,pool),raw_dev_subjects))
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/'bp_development_features_v3.joblib'
    # Cache only the preselected development features (no AAMI signals or
    # targets). This makes interrupted model fitting reproducible/resumable.
    cache_key=(tuple(sorted(train_ids)),tuple(sorted(val_ids)),tuple(sorted(chosen)),DEV.stat().st_size)
    loaded=joblib.load(cache) if cache.is_file() else None
    if loaded is not None and loaded.get('key')==cache_key:
        dev,attempted=loaded['frame'],loaded['attempted']
    else:
        dev,_,attempted=collect(DEV,chosen,subject_map=subject_map)
        joblib.dump(dict(key=cache_key,frame=dev,attempted=attempted),cache,compress=2)
    train=dev[dev.subject.isin(train_ids)].copy(); val=dev[dev.subject.isin(val_ids)].copy()
    columns=[c for c in dev.columns if c not in {'SBP','DBP','subject','segment'}]
    w=train.subject.map(1/train.subject.value_counts()).to_numpy(copy=True); w/=w.mean()
    models={}; selection={}
    for target in ('SBP','DBP'):
        candidates={'histgradient':HistGradientBoostingRegressor(max_iter=250,learning_rate=.06,max_leaf_nodes=25,l2_regularization=2.,random_state=42),
                    'lightgbm':lgb.LGBMRegressor(n_estimators=300,learning_rate=.055,num_leaves=31,min_child_samples=30,reg_lambda=2.,n_jobs=6,random_state=42,verbosity=-1)}
        best=None; results={}
        for name,m in candidates.items():
            m.fit(train[columns],train[target],sample_weight=w)
            v=_regression_metrics(val[target].to_numpy(),m.predict(val[columns])); results[name]=v
            if best is None or v['MAE_mmHg']<best[0]:best=(v['MAE_mmHg'],name,m)
        models[target]=best[2]; selection[target]=dict(selected=best[1],validation=results)
        print(target,'validation',best[1],best[0],flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(models=models,features=columns,fs=125,window_seconds=8,model='bp_v3',
                    training_subjects=sorted(train_ids),validation_subjects=sorted(val_ids)),OUT/'bp_v3.joblib',compress=3)
    # The models are frozen; only now read test waveforms and labels.
    with h5py.File(TEST,'r') as h:n=h['Subset/Signals'].shape[2]
    test,old,attempted_test=collect(TEST,range(n),include_old=True)
    old_bundle=joblib.load(OUT.parent.parent/'models_v2'/'bp_model.joblib')
    for target in ('SBP','DBP'):
        test[f'pred_{target}']=models[target].predict(test[columns])
        old[f'pred_{target}']=old_bundle['models'][target].predict(old[old_bundle['features']])
    common=set(test.segment)&set(old.segment)
    report=dict(mode='RESEARCH_EXPERIMENT_NOT_RELEASED',database='PulseDB VitalDB supplementary subsets',
                dev_file=DEV.name,blind_file=TEST.name,development_pool_segments=len(pool),max_segments_per_subject=10,
                dev_attempted=attempted,dev_valid=len(dev),
                train_subjects=len(train_ids),validation_subjects=len(val_ids),blind_subjects=len(test_subjects),
                removed_dev_subject_overlap=len(set(raw_dev_subjects)&test_subjects),
                subject_overlap_after_filter=0,train_rows=len(train),validation_rows=len(val),
                test_attempted=attempted_test,coverage_v2=len(old),coverage_v3=len(test),common_segments=len(common),
                selection=selection,common_segment_test={},own_coverage_test={},
                note='Published ten-second targets, latest eight seconds of ECG/PPG; no cuff or hardware validation. Development subset repurposed, AAMI test withheld.')
    for name,frame in [('v2',old),('v3',test)]:
        both=frame[frame.segment.isin(common)]
        report['common_segment_test'][name]={k:_regression_metrics(both[k],both[f'pred_{k}']) for k in ('SBP','DBP')}
        report['own_coverage_test'][name]={k:_regression_metrics(frame[k],frame[f'pred_{k}']) for k in ('SBP','DBP')}
    report['seconds']=time.perf_counter()-t
    (OUT/'bp_evaluation_v3.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('BP common test MAE',[(v,{k:round(x['MAE_mmHg'],2) for k,x in d.items()}) for v,d in report['common_segment_test'].items()],flush=True)


if __name__=='__main__':main()
