"""Optional small waveform+feature network; selected on development validation."""
from __future__ import annotations
import json,time,warnings
import h5py,joblib,numpy as np,pandas as pd
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

from experiments_bp_v4.bp_v4_runtime import OUT,predict_base,BPV4
from experiments_bp_v4.train_bp_v4 import DEV,score,subject_weights,balanced_weight,META
from experiments_v3.bp_v3 import window

WAVE_PATH=OUT/'bp_wave_v4.pt'


def normalized(x):
    x=np.asarray(x,dtype=np.float32);scale=max(float(np.percentile(x,95)-np.percentile(x,5)),1e-7)
    return np.clip((x-np.median(x))/scale,-5,5).astype(np.float32)


def waveform(ecg,ppg,fs=125):
    e,p=window(ecg,ppg,fs)
    e=resample_poly(normalized(e),1,4).astype(np.float32);p=resample_poly(normalized(p),1,4).astype(np.float32)
    # The derivative is normalized separately; the engineered feature branch
    # retains ECG-to-PPG timing at the original sampling resolution.
    d=normalized(np.gradient(p))
    return np.stack((p,d,e)).astype(np.float32)


def load_waveforms(path,indices):
    out=np.empty((len(indices),3,250),dtype=np.float32)
    with h5py.File(path,'r') as h:
        sig=h['Subset/Signals']
        for j,i in enumerate(indices):
            a=sig[-1000:,:2,int(i)];out[j]=waveform(a[:,0],a[:,1])
            if (j+1)%4096==0:print('Waveforms',j+1,'/',len(indices),flush=True)
    return out


class Block(nn.Module):
    def __init__(self,a,b,stride=1):
        super().__init__();self.f=nn.Sequential(nn.Conv1d(a,b,5,stride=stride,padding=2,bias=False),nn.BatchNorm1d(b),nn.SiLU(),
                    nn.Conv1d(b,b,3,padding=1,bias=False),nn.BatchNorm1d(b))
        self.skip=nn.Identity() if a==b and stride==1 else nn.Sequential(nn.Conv1d(a,b,1,stride=stride,bias=False),nn.BatchNorm1d(b))
    def forward(self,x):return F.silu(self.f(x)+self.skip(x))


class WaveFeatureNet(nn.Module):
    def __init__(self,n_features):
        super().__init__();self.wave=nn.Sequential(nn.Conv1d(3,24,9,stride=2,padding=4,bias=False),nn.BatchNorm1d(24),nn.SiLU(),
             Block(24,32,2),Block(32,48,2),Block(48,64,2),Block(64,64,1))
        self.feat=nn.Sequential(nn.Linear(n_features,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(176,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,2))
    def forward(self,w,x):
        z=self.wave(w);z=torch.cat((z.mean(dim=-1),z.amax(dim=-1),self.feat(x)),dim=1)
        return self.head(z)


def transform(x,center,scale):
    return np.nan_to_num(np.clip((np.asarray(x,dtype=np.float32)-center)/scale,-8,8),nan=0.,posinf=0.,neginf=0.).astype(np.float32)


def net_predict(net,w,x,ym,ys,batch=256):
    net.eval();out=[]
    with torch.inference_mode():
        for i in range(0,len(w),batch):out.append(net(torch.from_numpy(w[i:i+batch]),torch.from_numpy(x[i:i+batch])).numpy())
    return np.concatenate(out)*ys+ym


class NeuralBP:
    def __init__(self,path=WAVE_PATH):
        self.cfg=torch.load(path,map_location='cpu',weights_only=True)
        self.net=WaveFeatureNet(len(self.cfg['features']));self.net.load_state_dict(self.cfg['state']);self.net.eval()
        self.center=np.asarray(self.cfg['center'],dtype=np.float32);self.scale=np.asarray(self.cfg['scale'],dtype=np.float32)
        self.ym=np.asarray(self.cfg['target_mean'],dtype=np.float32);self.ys=np.asarray(self.cfg['target_scale'],dtype=np.float32)
    def predict(self,x,waveforms):
        return net_predict(self.net,waveforms,transform(x,self.center,self.scale),self.ym,self.ys)
    def blend(self,base,x,waveforms):
        pred=self.predict(x,waveforms);out={}
        for j,target in enumerate(('SBP','DBP')):
            weight=float(self.cfg['neural_weights'][target]);out[target]=(1-weight)*predict_base(base,x,target)+weight*pred[:,j]
        return out


class BPV4Hybrid(BPV4):
    """Optional tree+waveform blend for uncalibrated readings only."""
    def __init__(self):
        super().__init__();self.neural=NeuralBP()
    def estimate(self,ecg1,ppg,ecg2=None,*,fs=125,bp_calibration=None):
        if bp_calibration is not None:return super().estimate(ecg1,ppg,ecg2,fs=fs,bp_calibration=bp_calibration)
        f,x,i=self._input(ecg1,ppg,ecg2,fs);lead=ecg1 if i==1 else ecg2
        w=waveform(lead,ppg,fs)[None,:,:];p=self.neural.blend(self.bundle,x,w);sbp,dbp=float(p['SBP'][0]),float(p['DBP'][0])
        if not np.isfinite([sbp,dbp]).all() or not sbp>dbp>0:raise ValueError('Invalid pressure estimate')
        return dict(status='UNCALIBRATED_RESEARCH_ONLY',systolic_mmHg=sbp,diastolic_mmHg=dbp,display_mmHg=f'{round(sbp)}/{round(dbp)}',
                    calibrated=False,alerts_enabled=False,window_seconds=8,model='bp_v4_hybrid',heart_rate_bpm=f['hr_bpm'],
                    pulse_arrival_time_ms=f['pat_peak_mean_ms'],ecg_lead_used=i,calibration_reference_count=0)


def main():
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*');torch.manual_seed(42);torch.set_num_threads(5)
    t=time.perf_counter();tree=joblib.load(OUT/'bp_v4.joblib');dirs=sorted((OUT/'cache').glob('development_*'))
    if len(dirs)!=1:raise ValueError('Expected exactly one completed development feature cache')
    entries=[]
    for f in sorted(dirs[0].glob('*.joblib')):rows,_=joblib.load(f);entries.extend(rows)
    frame=pd.DataFrame(entries).sort_values('segment').reset_index(drop=True)
    assert not frame.segment.duplicated().any()
    train=frame.subject.isin(tree['train_subjects']).to_numpy();val=frame.subject.isin(tree['validation_subjects']).to_numpy()
    assert np.all(train|val) and not np.any(train&val)
    cols=tree['features']; x=frame[cols].to_numpy(dtype=np.float32);y=frame[['SBP','DBP']].to_numpy(dtype=np.float32)
    center=np.nan_to_num(np.nanmedian(x[train],axis=0),nan=0.).astype(np.float32)
    scale=np.nanpercentile(x[train],75,axis=0)-np.nanpercentile(x[train],25,axis=0);scale=np.where(np.isfinite(scale)&(scale>1e-5),scale,1.).astype(np.float32)
    xx=transform(x,center,scale);ym=y[train].mean(axis=0);ys=y[train].std(axis=0);yy=((y-ym)/ys).astype(np.float32)
    print('Loading waveform inputs',len(frame),flush=True);waves=load_waveforms(DEV,frame.segment)
    w=subject_weights(frame.loc[train,'subject']);w*=.5*(balanced_weight(y[train,0],'SBP')+balanced_weight(y[train,1],'DBP'));w=(w/w.mean()).astype(np.float32)
    ids=np.flatnonzero(train);v=np.flatnonzero(val);net=WaveFeatureNet(len(cols));opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.002)
    rng=np.random.default_rng(42);best=None;history=[];patience=0
    wt=torch.from_numpy(waves);xt=torch.from_numpy(xx);yt=torch.from_numpy(yy);weights=torch.from_numpy(w)
    for epoch in range(1,25):
        net.train();perm=rng.permutation(len(ids));total=0.
        for st in range(0,len(perm),128):
            q=perm[st:st+128];a=ids[q];opt.zero_grad();pred=net(wt[a],xt[a]);loss=(F.smooth_l1_loss(pred,yt[a],reduction='none',beta=.6).mean(dim=1)*weights[q]).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=float(loss.detach())*len(q)
        p=net_predict(net,waves[v],xx[v],ym,ys);m=[score(y[v,j],p[:,j],target) for j,target in enumerate(('SBP','DBP'))]
        rank=sum(m[j][0]/ys[j] for j in range(2));history.append(dict(epoch=epoch,loss=total/len(ids),SBP_MAE=m[0][1],DBP_MAE=m[1][1]))
        print('Wave epoch',epoch,'val MAE',round(m[0][1],2),round(m[1][1],2),flush=True)
        if best is None or rank<best[0]-1e-4:best=(rank,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch);patience=0
        else:patience+=1
        if patience>=6:break
        if epoch in (8,15):
            for g in opt.param_groups:g['lr']*=.5
    net.load_state_dict(best[1]);p=net_predict(net,waves[v],xx[v],ym,ys);weights_selected={};metrics={}
    for j,target in enumerate(('SBP','DBP')):
        base=predict_base(tree,x[v],target);w=min((0.,.25,.5,.75,1.),key=lambda w:score(y[v,j],w*p[:,j]+(1-w)*base,target)[0]);weights_selected[target]=w
        metrics[target]=dict(tree_MAE=score(y[v,j],base,target)[1],neural_MAE=score(y[v,j],p[:,j],target)[1],blend_MAE=score(y[v,j],w*p[:,j]+(1-w)*base,target)[1],neural_weight=w)
    cfg=dict(state=best[1],features=cols,center=center.tolist(),scale=scale.tolist(),target_mean=ym.tolist(),target_scale=ys.tolist(),neural_weights=weights_selected)
    torch.save(cfg,WAVE_PATH);(OUT/'wave_training_v4.json').write_text(json.dumps(dict(best_epoch=best[2],validation=metrics,history=history,seconds=time.perf_counter()-t),indent=2),encoding='utf-8')
    print('Wave validation selected',metrics,flush=True)


if __name__=='__main__':main()
