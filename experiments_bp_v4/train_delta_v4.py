"""Learn pressure changes anchored to a supplied reference on development data."""
from __future__ import annotations
import json,time,warnings
import joblib,numpy as np,pandas as pd,lightgbm as lgb
from smart_wristband_v2 import _regression_metrics
from experiments_bp_v4.bp_v4_runtime import OUT,BPV4,pair_matrix,predict_calibrated
from experiments_bp_v4.train_bp_v4 import training_pairs,fixed_reference_pairs,subject_weights,score

DELTA_PATH=OUT/'bp_delta_v4.joblib'


def predict_delta_refined(bundle,cfg,x,ref,bp,target):
    c=cfg[target];j=0 if target=='SBP' else 1;reference=bp[:,j]
    old=predict_calibrated(bundle,x,ref,bp,target)
    if c['delta_weight']==0:return reference+c['change_weight']*(old-reference)
    raw=c['model'].predict(pair_matrix(x,ref,bp));self_delta=c['model'].predict(pair_matrix(ref,ref,bp))
    anchored=reference+raw-c['self_weight']*self_delta
    mixed=c['delta_weight']*anchored+(1-c['delta_weight'])*old
    return reference+c['change_weight']*(mixed-reference)


class BPV4Delta(BPV4):
    def __init__(self):super().__init__();self.delta=joblib.load(DELTA_PATH)
    def _predict_calibration(self,x,ref,bp,target):return predict_delta_refined(self.bundle,self.delta,x,ref,bp,target)


def main():
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*');t=time.perf_counter();bundle=joblib.load(OUT/'bp_v4.joblib')
    dirs=sorted((OUT/'cache').glob('development_*'));assert len(dirs)==1
    rows=[]
    for p in sorted(dirs[0].glob('*.joblib')):r,_=joblib.load(p);rows.extend(r)
    df=pd.DataFrame(rows).sort_values('segment');tr=df[df.subject.isin(bundle['train_subjects'])].reset_index(drop=True);va=df[df.subject.isin(bundle['validation_subjects'])].reset_index(drop=True)
    x=tr[bundle['features']].to_numpy(dtype=np.float32);xv=va[bundle['features']].to_numpy(dtype=np.float32)
    a,b,pairs=training_pairs(tr,x,np.random.default_rng(7));av,bv=fixed_reference_pairs(va)
    bp=va[['SBP','DBP']].to_numpy(dtype=np.float32)[bv];pv=pair_matrix(xv[av],xv[bv],bp);ps=pair_matrix(xv[bv],xv[bv],bp)
    w=subject_weights(tr.subject.to_numpy()[a]);cfg={};results={}
    for j,target in enumerate(('SBP','DBP')):
        label=tr[target].to_numpy();delta=label[a]-label[b];yv=va[target].to_numpy()[av]
        m=lgb.LGBMRegressor(objective='huber',alpha=.9,n_estimators=280,num_leaves=31,learning_rate=.065,max_bin=127,
            min_child_samples=50,reg_lambda=5.,subsample=.85,subsample_freq=1,colsample_bytree=.75,n_jobs=6,random_state=54,verbosity=-1)
        m.fit(pairs,delta,sample_weight=w)
        d=m.predict(pv);self_d=m.predict(ps);reference=bp[:,j];old=predict_calibrated(bundle,xv[av],xv[bv],bp,target)
        options=[]
        for sw in (0.,.5,1.):
            anchored=reference+d-sw*self_d
            for dw in (0.,.25,.5,.75,1.):
                mix=dw*anchored+(1-dw)*old
                for cw in (0.,.5,.75,1.):
                    pred=reference+cw*(mix-reference);options.append((score(yv,pred,target)[0],sw,dw,cw,pred))
        _,sw,dw,cw,pred=min(options,key=lambda z:z[0]);cfg[target]=dict(model=m,self_weight=sw,delta_weight=dw,change_weight=cw)
        results[target]=dict(existing_reference=_regression_metrics(yv,old),refined_reference=_regression_metrics(yv,pred),
                self_weight=sw,delta_weight=dw,change_weight=cw)
        print('Delta',target,'validation before',round(np.mean(np.abs(yv-old)),2),'after',round(np.mean(np.abs(yv-pred)),2),
              'weights',sw,dw,cw,flush=True)
    joblib.dump(cfg,DELTA_PATH,compress=3);(OUT/'delta_training_v4.json').write_text(json.dumps(dict(validation=results,seconds=time.perf_counter()-t),indent=2),encoding='utf-8')


if __name__=='__main__':main()
