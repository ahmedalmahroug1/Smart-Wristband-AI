"""Experimental BP path using identical 8-second feature code at fit and use."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import find_peaks,peak_widths
import joblib

from smart_wristband_v2 import extract_vital_features,_bandpass,_detect_ppg_peaks
from experiments_v3.ecg_v3 import resample
from experiments_v3.data_v3 import OUT

FS=125


def window(ecg,ppg,fs=FS):
    a,b=np.asarray(ecg,dtype=np.float64),np.asarray(ppg,dtype=np.float64)
    if a.ndim!=1 or b.ndim!=1 or len(a)!=len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Two aligned finite ECG/PPG arrays required')
    if len(a)<8*fs:raise ValueError('Need eight seconds of ECG/PPG')
    a=resample(a[-8*fs:],fs,FS); b=resample(b[-8*fs:],fs,FS)
    return a[-8*FS:],b[-8*FS:]


def features(ecg,ppg,fs=FS):
    ecg,p=window(ecg,ppg,fs)
    scale=float(np.percentile(p,95)-np.percentile(p,5))
    if scale<1e-8:raise ValueError('Flat PPG')
    p=(p-np.median(p))/scale
    f=extract_vital_features(ecg,p,FS)
    filtered=_bandpass(p,FS,.5,8.)
    peaks=_detect_ppg_peaks(filtered,FS)
    if len(peaks)<3:raise ValueError('Insufficient PPG cycles')
    if np.median(filtered[peaks])<0:filtered=-filtered
    peaks,_=find_peaks(filtered,distance=int(.30*FS),prominence=max(np.std(filtered)*.2,1e-6))
    if len(peaks)<3:raise ValueError('Insufficient PPG crests')
    widths=peak_widths(filtered,peaks,rel_height=.5)[0]*1000/FS
    cycle=np.diff(peaks)/FS
    troughs,_=find_peaks(-filtered,distance=int(.25*FS))
    rises,falls,areas=[],[],[]
    for peak in peaks:
        before=troughs[troughs<peak]; after=troughs[troughs>peak]
        if not len(before) or not len(after):continue
        left,right=before[-1],after[0]
        if right-left<.25*FS or right-left>2.5*FS:continue
        rises.append((peak-left)/FS); falls.append((right-peak)/FS)
        pulse=filtered[left:right+1]; area=np.mean(pulse-np.min(pulse))/max(np.ptp(pulse),1e-8)
        areas.append(float(area))
    if len(rises)<2:raise ValueError('Insufficient complete pulse shapes')
    for name,values in [('ppg_cycle',cycle),('ppg_half_width',widths),('ppg_rise',rises),('ppg_fall',falls),('ppg_area',areas)]:
        f[name+'_median']=float(np.median(values)); f[name+'_std']=float(np.std(values))
    f['rise_fall_ratio']=float(np.median(rises)/max(np.median(falls),1e-6))
    f['ppg_pulse_count']=float(len(peaks))
    return f


class BPV3:
    def __init__(self,path=OUT/'bp_v3.joblib'):
        self.bundle=joblib.load(path)

    def estimate(self,ecg1,ppg,ecg2=None,*,fs=125,bp_calibration=None):
        for idx,lead in enumerate((ecg1,ecg2),1):
            if lead is None:continue
            try:f=features(lead,ppg,fs); break
            except ValueError:continue
        else:raise ValueError('No valid synchronized BP window')
        x=pd.DataFrame([{key:f[key] for key in self.bundle['features']}])
        sbp,dbp=(float(self.bundle['models'][k].predict(x)[0]) for k in ('SBP','DBP'))
        if bp_calibration is not None:
            if bp_calibration.get('model')!='bp_v3' or bp_calibration.get('ecg_lead_used')!=idx:
                raise ValueError('Recalibrate for this model and ECG lead')
            sbp+=float(bp_calibration['sbp_offset']); dbp+=float(bp_calibration['dbp_offset'])
        if not np.isfinite([sbp,dbp]).all() or not sbp>dbp>0:raise ValueError('Invalid BP estimate')
        return dict(status='CALIBRATED_RESEARCH_ESTIMATE' if bp_calibration else 'UNCALIBRATED_RESEARCH_ONLY',
                    systolic_mmHg=sbp,diastolic_mmHg=dbp,display_mmHg=f'{round(sbp)}/{round(dbp)}',
                    calibrated=bp_calibration is not None,alerts_enabled=False,window_seconds=8,
                    heart_rate_bpm=f['hr_bpm'],pulse_arrival_time_ms=f['pat_peak_mean_ms'],ecg_lead_used=idx,model='bp_v3')

    def calibrate_from_cuff(self,ecg1,ppg,reference_sbp,reference_dbp,ecg2=None,*,fs=125):
        sbp,dbp=float(reference_sbp),float(reference_dbp)
        if not np.isfinite([sbp,dbp]).all() or not sbp>dbp>0:raise ValueError('Invalid external reference')
        estimate=self.estimate(ecg1,ppg,ecg2,fs=fs)
        return dict(model='bp_v3',ecg_lead_used=estimate['ecg_lead_used'],
                    sbp_offset=sbp-estimate['systolic_mmHg'],dbp_offset=dbp-estimate['diastolic_mmHg'])
