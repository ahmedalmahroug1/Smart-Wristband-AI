"""Pressure-only candidate with scale-normalized pulse morphology and calibration.

Both fitting and runtime use exactly the latest eight seconds of synchronized
ECG/PPG. No pressure reference is required in the uncalibrated mode.
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
import joblib
from scipy.signal import butter,sosfiltfilt,find_peaks
from scipy.stats import skew,kurtosis

from ecg_research_runtime import ROOT
from smart_wristband_v2 import BP_FEATURES,extract_vital_features,detect_r_peaks
from experiments_v3.bp_v3 import window,features as features_v3

OUT=ROOT/'experiments_bp_v4'/'artifacts'
FS=125
FEATURE_VERSION=1
V3_COLS=list(BP_FEATURES)+[f'{name}_{stat}' for name in ('ppg_cycle','ppg_half_width','ppg_rise','ppg_fall','ppg_area') for stat in ('median','std')]+['rise_fall_ratio','ppg_pulse_count']
PPG_SOS=butter(3,(.4,12),btype='bandpass',fs=FS,output='sos')
ECG_SOS=butter(3,(5,25),btype='bandpass',fs=FS,output='sos')
PULSE_NAMES=('duration','rise','fall','rise_frac','area','area_pre','area_post','area_ratio','width25','width50','width75',
             'max_slope','min_slope','max_acc','min_acc','amp','pat_foot','pat_slope','pat_peak')


def _stats(out,prefix,values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if len(a):
        out[prefix+'_median']=float(np.median(a));out[prefix+'_iqr']=float(np.percentile(a,75)-np.percentile(a,25));out[prefix+'_std']=float(np.std(a))
    else:
        for k in ('median','iqr','std'):out[prefix+'_'+k]=np.nan


def _pulses(p):
    peaks,_=find_peaks(p,distance=int(.30*FS),prominence=max(float(np.std(p))*.30,.06))
    troughs,_=find_peaks(-p,distance=int(.24*FS))
    found=[]
    for peak in peaks:
        left=troughs[troughs<peak];right=troughs[troughs>peak]
        if len(left) and len(right):
            a,b=int(left[-1]),int(right[0]);peak=int(peak)
            if .28*FS<=b-a<=2.5*FS and peak-a>=2 and b-peak>=2:found.append((a,peak,b))
    return found


def _orient(p):
    options=[]
    for sign in (1.,-1.):
        v=sign*p; pulses=_pulses(v)
        ratio=float(np.median([(k-a)/(b-a) for a,k,b in pulses])) if pulses else .5
        options.append((len(pulses)*(1+.4*(.5-ratio)),v,pulses))
    _,v,pulses=max(options,key=lambda z:z[0]);return v,pulses


def _spectrum(p):
    power=np.abs(np.fft.rfft((p-np.mean(p))*np.hanning(len(p))))**2
    hz=np.fft.rfftfreq(len(p),1/FS);mask=(hz>=.4)&(hz<=12)
    total=max(float(np.sum(power[mask])),1e-12); out={}
    for name,lo,hi in [('low',.4,1.5),('mid',1.5,3),('harmonic',3,6),('high',6,12)]:
        out['ppg_power_'+name]=float(np.sum(power[(hz>=lo)&(hz<hi)])/total)
    q=power[mask]/total;out['ppg_spectral_entropy']=float(-np.sum(q*np.log(q+1e-12)))
    out['ppg_spectral_centroid']=float(np.sum(hz[mask]*q));out['ppg_dominant_hz']=float(hz[mask][np.argmax(q)])
    return out


def features(ecg,ppg,fs=125):
    ecg,ppg=window(ecg,ppg,fs)
    s=float(np.percentile(ppg,95)-np.percentile(ppg,5))
    if s<1e-8:raise ValueError('Flat PPG')
    p=(ppg-np.median(ppg))/s
    try:base=features_v3(ecg,ppg,FS)
    except ValueError:
        # Keep coverage if a basic aligned PPG window is valid even though the
        # richer V3 pulse-shape landmarks cannot all be extracted.
        base=extract_vital_features(ecg,p,FS)
    out={k:float(base.get(k,np.nan)) for k in V3_COLS}
    filt=sosfiltfilt(PPG_SOS,p); oriented,pulses=_orient(filt)
    r=detect_r_peaks(ecg,None,FS);r=np.asarray(r,dtype=int)
    vals={k:[] for k in PULSE_NAMES}; templates=[]
    for a,k,b in pulses:
        raw=oriented[a:b+1];baseline=np.linspace(raw[0],raw[-1],len(raw));wave=raw-baseline
        amp=float(np.max(wave));n=b-a
        if amp<=1e-5:continue
        v=wave/amp; templates.append(np.interp(np.linspace(0,1,40),np.linspace(0,1,len(v)),v))
        peak=k-a;pre=v[:peak+1];post=v[peak:];dv=np.gradient(v)*FS;dd=np.gradient(dv)*FS
        a1=float(np.sum(np.clip(pre,0,None))/len(v));a2=float(np.sum(np.clip(post,0,None))/len(v))
        pairs={'duration':n/FS,'rise':peak/FS,'fall':(n-peak)/FS,'rise_frac':peak/n,'area':float(np.mean(v)),
               'area_pre':a1,'area_post':a2,'area_ratio':a1/max(a2,1e-6),
               'width25':float(np.sum(v>=.25)/FS),'width50':float(np.sum(v>=.5)/FS),'width75':float(np.sum(v>=.75)/FS),
               'max_slope':float(np.max(dv)),'min_slope':float(np.min(dv)),
               'max_acc':float(np.max(dd)),'min_acc':float(np.min(dd)),'amp':amp}
        for name,val in pairs.items():vals[name].append(val)
        # Use the preceding automatically detected R peak, not expert labels.
        j=int(np.searchsorted(r,a,side='right'))-1
        if j>=0:
            foot=(a-r[j])/FS;slope=(a+int(np.argmax(dv[:peak+1]))-r[j])/FS;crest=(k-r[j])/FS
            if 0<=foot<=.65 and .04<=crest<=.85:
                vals['pat_foot'].append(foot);vals['pat_slope'].append(slope);vals['pat_peak'].append(crest)
    for k,v in vals.items():_stats(out,'shape_'+k,v)
    if len(templates):
        t=np.asarray(templates);med=np.median(t,axis=0);iqr=np.percentile(t,75,axis=0)-np.percentile(t,25,axis=0)
    else:med=iqr=np.full(40,np.nan)
    for i,v in enumerate(med):out[f'template_{i:02d}']=float(v)
    for i in range(0,40,4):out[f'template_iqr_{i:02d}']=float(iqr[i])
    out['usable_pulse_count']=float(len(templates));out['pat_coverage']=len(vals['pat_peak'])/max(1,len(templates))
    out.update(_spectrum(oriented))
    out['ppg_skew_robust']=float(skew(oriented));out['ppg_kurtosis_robust']=float(kurtosis(oriented))
    ecg_band=sosfiltfilt(ECG_SOS,ecg);es=max(float(np.percentile(ecg,95)-np.percentile(ecg,5)),1e-8)
    out['ecg_qrs_energy_relative']=float(np.sqrt(np.mean(ecg_band**2))/es)
    rr=np.diff(r)/FS;_stats(out,'ecg_rr_robust',rr)
    if len(rr) and len(vals['duration']):out['pulse_rr_ratio']=float(np.median(vals['duration'])/max(np.median(rr),1e-6))
    else:out['pulse_rr_ratio']=np.nan
    return out


def pair_matrix(current,reference,reference_bp):
    a,b=np.asarray(current,dtype=np.float32),np.asarray(reference,dtype=np.float32)
    bp=np.asarray(reference_bp,dtype=np.float32)
    return np.concatenate((a,b,a-b,bp),axis=1)


def predict_base(bundle,x, target):
    cfg=bundle['base'][target]; out=np.zeros(len(x),dtype=float)
    for name,weight in cfg['blend'].items():
        if weight:out+=weight*cfg['models'][name].predict(x)
    return out


def predict_calibrated(bundle,x,ref_x,ref_bp,target):
    s=bundle['calibration'][target];base=predict_base(bundle,x,target);ref_base=predict_base(bundle,ref_x,target)
    j=0 if target=='SBP' else 1
    paired=s['model'].predict(pair_matrix(x,ref_x,ref_bp))
    offset=base+s['offset_weight']*(ref_bp[:,j]-ref_base)
    return s['blend_pair']*paired+(1-s['blend_pair'])*offset


class BPV4:
    def __init__(self,path=OUT/'bp_v4.joblib'):
        self.bundle=joblib.load(path)
        if self.bundle.get('feature_version')!=FEATURE_VERSION:raise ValueError('Unsupported BP feature version')

    def _input(self,ecg1,ppg,ecg2,fs):
        for i,lead in enumerate((ecg1,ecg2),1):
            if lead is None:continue
            try:
                f=features(lead,ppg,fs);x=np.asarray([[f[k] for k in self.bundle['features']]],dtype=np.float32)
                return f,x,i
            except ValueError:pass
        raise ValueError('No valid synchronized pressure window')

    def _predict_calibration(self,x,ref,bp,target):
        return predict_calibrated(self.bundle,x,ref,bp,target)

    def calibrate_from_cuff(self,ecg1,ppg,reference_sbp,reference_dbp,ecg2=None,*,fs=125):
        sbp,dbp=float(reference_sbp),float(reference_dbp)
        if not np.isfinite([sbp,dbp]).all() or not sbp>dbp>0:raise ValueError('Invalid cuff reference')
        _,x,i=self._input(ecg1,ppg,ecg2,fs)
        return dict(model='bp_v4',feature_version=FEATURE_VERSION,ecg_lead_used=i,reference_sbp=sbp,reference_dbp=dbp,
                    reference_features=[float(v) if np.isfinite(v) else None for v in x[0]])

    @staticmethod
    def combine_calibrations(references):
        """Combine repeated external references acquired from the same person."""
        refs=list(references)
        if not 1<=len(refs)<=5:raise ValueError('Expected one to five external calibration readings')
        first=refs[0]
        if any(r.get('model')!='bp_v4' or r.get('feature_version')!=FEATURE_VERSION or
               r.get('ecg_lead_used')!=first.get('ecg_lead_used') for r in refs):
            raise ValueError('References must use the same model, lead and person')
        return dict(model='bp_v4',feature_version=FEATURE_VERSION,ecg_lead_used=first['ecg_lead_used'],references=refs)

    def estimate(self,ecg1,ppg,ecg2=None,*,fs=125,bp_calibration=None):
        f,x,i=self._input(ecg1,ppg,ecg2,fs)
        if bp_calibration is None:
            result=[float(predict_base(self.bundle,x,t)[0]) for t in ('SBP','DBP')]
        else:
            c=bp_calibration
            if c.get('model')!='bp_v4' or c.get('feature_version')!=FEATURE_VERSION or c.get('ecg_lead_used')!=i:
                raise ValueError('Reference belongs to another model or lead; recalibrate')
            records=c.get('references',[c])
            if not 1<=len(records)<=5:raise ValueError('Invalid number of references')
            if any(r.get('model')!='bp_v4' or r.get('feature_version')!=FEATURE_VERSION or r.get('ecg_lead_used')!=i for r in records):
                raise ValueError('Mismatched calibration reference')
            ref=np.asarray([[np.nan if v is None else v for v in r['reference_features']] for r in records],dtype=np.float32)
            bp=np.asarray([[r['reference_sbp'],r['reference_dbp']] for r in records],dtype=np.float32)
            if ref.shape!=(len(records),x.shape[1]) or not np.isfinite(bp).all() or not np.all(bp[:,0]>bp[:,1]) or not np.all(bp[:,1]>0):raise ValueError('Invalid calibration')
            xx=np.repeat(x,len(records),axis=0)
            result=[float(np.mean(self._predict_calibration(xx,ref,bp,t))) for t in ('SBP','DBP')]
        sbp,dbp=result
        if not np.isfinite(result).all() or not sbp>dbp>0:raise ValueError('Invalid pressure estimate')
        return dict(status='CALIBRATED_RESEARCH_ESTIMATE' if bp_calibration else 'UNCALIBRATED_RESEARCH_ONLY',
                    systolic_mmHg=sbp,diastolic_mmHg=dbp,display_mmHg=f'{round(sbp)}/{round(dbp)}',calibrated=bp_calibration is not None,
                    alerts_enabled=False,window_seconds=8,model='bp_v4',heart_rate_bpm=f['hr_bpm'],pulse_arrival_time_ms=f['pat_peak_mean_ms'],ecg_lead_used=i,
                    calibration_reference_count=len(bp_calibration.get('references',[bp_calibration])) if bp_calibration is not None else 0)
