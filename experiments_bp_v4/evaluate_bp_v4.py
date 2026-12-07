"""Frozen subject-disjoint comparison, with and without one reference reading."""
from __future__ import annotations
import argparse,json,time,warnings
import h5py,joblib,numpy as np,pandas as pd
from ecg_research_runtime import ROOT
from smart_wristband_v2 import _regression_metrics
from experiments_v3.data_v3 import OUT as V3_OUT
from experiments_bp_v4.bp_v4_runtime import OUT,predict_base,predict_calibrated
from experiments_bp_v4.train_bp_v4 import HISTORICAL_TEST,BLIND_TEST,subject_at,extract,fixed_reference_pairs,score
from release_integrity import matches_release


def historical_ids():
    with h5py.File(HISTORICAL_TEST,'r') as h:
        n=h['Subset/Signals'].shape[2]; m=subject_at(h,range(n))
    return list(range(n)),m


def blind_ids(bundle,historical_subjects):
    rng=np.random.default_rng(20261208)
    forbidden=set(bundle['train_subjects'])|set(bundle['validation_subjects'])|set(historical_subjects)
    with h5py.File(BLIND_TEST,'r') as h:
        n=h['Subset/Signals'].shape[2]; pool=np.sort(rng.choice(n,min(n,24000),replace=False));m=subject_at(h,pool)
    grouped={}
    for i,s in m.items():
        if s not in forbidden:grouped.setdefault(s,[]).append(i)
    patients=sorted(grouped)
    if len(patients)>400:patients=sorted(rng.choice(patients,400,replace=False))
    chosen=[]
    for s in patients:
        group=np.asarray(sorted(grouped[s]),dtype=int)
        if len(group)>10:group=rng.choice(group,10,replace=False)
        chosen+=group.tolist()
    assert chosen and not(set(patients)&forbidden)
    return chosen,{i:m[i] for i in chosen},dict(source_segments=n,identity_pool=len(pool),eligible_sampled_subjects=len(grouped),
            chosen_subjects=len(patients),excluded_overlap_subjects=len(set(m.values())&forbidden),subject_overlap_after_filter=0)


def metrics(y,p,subject,target):
    out=_regression_metrics(np.asarray(y),np.asarray(p));err=np.abs(np.asarray(y)-np.asarray(p));subject=np.asarray(subject)
    out['subject_macro_MAE_mmHg']=float(np.mean([np.mean(err[subject==s]) for s in np.unique(subject)]))
    out['pressure_range_macro_MAE_mmHg']=score(y,p,target)[2]
    return out


def multi_reference_pairs(frame,k=3):
    now=[];refs=[]
    for _,g in frame.sort_values('segment').groupby('subject',sort=True):
        ids=g.index.to_numpy(dtype=int)
        if len(ids)<=k:continue
        for i in ids[k:]:now.append(i);refs.append(ids[:k])
    return np.asarray(now,dtype=int),np.asarray(refs,dtype=int)


def evaluate(path,ids,mapping,bundle,old2,old3,workers,name):
    frame,old=extract(path,ids,mapping,workers,name,include_old=True)
    v3_available=frame[np.isfinite(frame[old3['features']]).all(axis=1)].copy()
    coverage=dict(v2=len(old),v3=len(v3_available),v4=len(frame))
    common=sorted(set(frame.segment)&set(old.segment)&set(v3_available.segment))
    if len(common)<10:raise ValueError('Not enough common windows')
    frame=frame.set_index('segment').loc[common].reset_index();old=old.set_index('segment').loc[common].reset_index()
    x=frame[bundle['features']].to_numpy(dtype=np.float32);x2=old[old2['features']];x3=frame[old3['features']]
    hybrid=None
    if (OUT/'bp_wave_v4.pt').is_file():
        from experiments_bp_v4.bp_wave_model import NeuralBP,load_waveforms
        neural=NeuralBP();hybrid=neural.blend(bundle,x,load_waveforms(path,common))
    delta_cfg=None
    if (OUT/'bp_delta_v4.joblib').is_file():
        from experiments_bp_v4.train_delta_v4 import predict_delta_refined
        delta_cfg=joblib.load(OUT/'bp_delta_v4.joblib')
    # Pair references from common valid windows so all methods see identical
    # readings; choose the fixed segment ID, not its pressure or its error.
    a,b=fixed_reference_pairs(frame);ref_bp=frame[['SBP','DBP']].to_numpy(dtype=np.float32)[b]
    am,bm=multi_reference_pairs(frame,3)
    a5,b5=multi_reference_pairs(frame,5)
    uncal={};with_ref={};multi={};multi5={};all_predictions={};cal_predictions={}
    for j,target in enumerate(('SBP','DBP')):
        y=frame[target].to_numpy();pred={'v2':old2['models'][target].predict(x2),'v3':old3['models'][target].predict(x3),'v4':predict_base(bundle,x,target)}
        if hybrid is not None:pred['v4_hybrid']=hybrid[target]
        all_predictions[target]=pred
        uncal[target]={k:metrics(y,v,frame.subject,target) for k,v in pred.items()}
        pcal={'reference_only':ref_bp[:,j],'v2_classic_offset':pred['v2'][a]+ref_bp[:,j]-pred['v2'][b],
              'v3_classic_offset':pred['v3'][a]+ref_bp[:,j]-pred['v3'][b],
              'v2_uncalibrated':pred['v2'][a],'v3_uncalibrated':pred['v3'][a],
              'v4_uncalibrated':pred['v4'][a],
              'v4_reference_assisted':predict_calibrated(bundle,x[a],x[b],ref_bp,target)}
        if hybrid is not None:pcal['v4_hybrid_uncalibrated']=pred['v4_hybrid'][a]
        if delta_cfg is not None:pcal['v4_delta_reference']=predict_delta_refined(bundle,delta_cfg,x[a],x[b],ref_bp,target)
        cal_predictions[target]=pcal
        with_ref[target]={k:metrics(y[a],v,frame.subject.to_numpy()[a],target) for k,v in pcal.items()}
        if len(am):
            current=np.repeat(am,3);reference=bm.reshape(-1);ref_multi=frame[['SBP','DBP']].to_numpy(dtype=np.float32)[reference]
            multi_pred=predict_calibrated(bundle,x[current],x[reference],ref_multi,target).reshape(-1,3).mean(axis=1)
            first_ref=bm[:,0];fr=frame[['SBP','DBP']].to_numpy(dtype=np.float32)[first_ref]
            one_same=predict_calibrated(bundle,x[am],x[first_ref],fr,target)
            multi[target]={k:metrics(y[am],v,frame.subject.to_numpy()[am],target) for k,v in {
                'v4_uncalibrated':pred['v4'][am],'v4_one_reference_same_windows':one_same,'v4_three_references':multi_pred}.items()}
            if delta_cfg is not None:
                one_delta=predict_delta_refined(bundle,delta_cfg,x[am],x[first_ref],fr,target)
                three_delta=predict_delta_refined(bundle,delta_cfg,x[current],x[reference],ref_multi,target).reshape(-1,3).mean(axis=1)
                multi[target]['v4_delta_one_reference']=metrics(y[am],one_delta,frame.subject.to_numpy()[am],target)
                multi[target]['v4_delta_three_references']=metrics(y[am],three_delta,frame.subject.to_numpy()[am],target)
        if len(a5):
            labels=frame[['SBP','DBP']].to_numpy(dtype=np.float32);subject=frame.subject.to_numpy()[a5]
            result={'v4_uncalibrated':pred['v4_hybrid'][a5] if 'v4_hybrid' in pred else pred['v4'][a5]}
            for k in (1,3,5):
                now=np.repeat(a5,k);rb=b5[:,:k].reshape(-1);refs=labels[rb]
                if delta_cfg is None:est=predict_calibrated(bundle,x[now],x[rb],refs,target)
                else:est=predict_delta_refined(bundle,delta_cfg,x[now],x[rb],refs,target)
                result[f'v4_{k}_references']=est.reshape(-1,k).mean(axis=1)
            result['reference_only_5']=labels[b5,j].mean(axis=1)
            result['v3_classic_offset_5']=pred['v3'][a5]+(labels[b5,j]-pred['v3'][b5]).mean(axis=1)
            multi5[target]={k:metrics(y[a5],v,subject,target) for k,v in result.items()}
        print(name,target,'uncal',[(k,round(v['MAE_mmHg'],2)) for k,v in uncal[target].items()],
              'one reference',[(k,round(v['MAE_mmHg'],2)) for k,v in with_ref[target].items()],flush=True)
    def invalid_pairs(p):
        return {name:int(np.sum(~(np.isfinite(p['SBP'][name])&np.isfinite(p['DBP'][name])&(p['SBP'][name]>p['DBP'][name])&(p['DBP'][name]>0)))) for name in p['SBP']}
    return dict(requested_windows=len(ids),requested_subjects=len(set(mapping.values())),common_windows=len(common),
                common_subjects=int(frame.subject.nunique()),reference_scored_windows=len(a),reference_subjects=len(set(frame.subject.to_numpy()[a])),
                coverage=coverage,uncalibrated=uncal,one_reference=with_ref,three_reference_same_windows=multi,three_reference_scored_windows=len(am),
                five_reference_same_windows=multi5,five_reference_scored_windows=len(a5),
                invalid_output_pairs_uncalibrated=invalid_pairs(all_predictions),invalid_output_pairs_reference=invalid_pairs(cal_predictions),
                note='Same common windows for every method; one simulated reference per person excluded from scoring.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--historical-only',action='store_true');args=p.parse_args()
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*');t=time.perf_counter()
    v4=joblib.load(OUT/'bp_v4.joblib');v3=joblib.load(V3_OUT/'bp_v3.joblib');v2=joblib.load(ROOT/'models_v2'/'bp_model.joblib')
    hids,hmap=historical_ids()
    if args.historical_only:
        historical=evaluate(HISTORICAL_TEST,hids,hmap,v4,v2,v3,args.workers,'historical_aami')
        (OUT/'historical_aami_v4.json').write_text(json.dumps(historical,indent=2),encoding='utf-8')
        return
    ids,mapping,meta=blind_ids(v4,set(hmap.values()))
    print('New blind sampled subjects',meta,'windows',len(ids),flush=True)
    blind=evaluate(BLIND_TEST,ids,mapping,v4,v2,v3,args.workers,'blind_calfree')
    historical=evaluate(HISTORICAL_TEST,hids,hmap,v4,v2,v3,args.workers,'historical_aami')
    checks={}
    for target in ('SBP','DBP'):
        u=blind['uncalibrated'][target];candidate='v4_hybrid' if 'v4_hybrid' in u else 'v4'
        a,b=u[candidate]['MAE_mmHg'],u['v3']['MAE_mmHg']
        c=blind['one_reference'][target];candidate_ref='v4_delta_reference' if 'v4_delta_reference' in c else 'v4_reference_assisted'
        candidate_uncal='v4_hybrid_uncalibrated' if 'v4_hybrid_uncalibrated' in c else 'v4_uncalibrated'
        checks[target+'_uncalibrated']=dict(passed=a<b,v3=b,v4=a,validation_selected_model=candidate)
        checks[target+'_reference']=dict(passed=c[candidate_ref]['MAE_mmHg']<min(c['v3_classic_offset']['MAE_mmHg'],c[candidate_uncal]['MAE_mmHg']),
                 v3_offset=c['v3_classic_offset']['MAE_mmHg'],v4_uncalibrated=c[candidate_uncal]['MAE_mmHg'],v4_reference=c[candidate_ref]['MAE_mmHg'],validation_selected_model=candidate_ref)
    old_unchanged=matches_release('models_v2/bp_model.joblib')
    report=dict(mode='RESEARCH_EXPERIMENT',new_blind=blind,blind_identity_protocol=meta,historical_aami=historical,checks=checks,
                old_v2_weights_match_release_manifest=old_unchanged,seconds=time.perf_counter()-t,
                note='CalFree sample excludes all development and historical AAMI subjects; test labels used only for scoring or the explicitly simulated reference. Filtered hospital signals, not physical wrist clinical validation.')
    (OUT/'evaluation_v4.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Checks',json.dumps(checks),flush=True)


if __name__=='__main__':main()
