"""Opt-in V3 experimental two-stage stream. V2 remains unchanged."""
from __future__ import annotations
import math
import joblib
import numpy as np
from ecg_research_runtime import FS
from wristband_stream import WristbandStream
from wristband_unified import WristbandResearch
from experiments_v3.ecg_v3 import prepare,features,CLASSES
from experiments_v3.data_v3 import OUT


class ConfirmationV3:
    def __init__(self): self.bundle=joblib.load(OUT/'ecg_confirmation_v3.joblib')
    def predict(self,raw,fs):
        _,morph,d=prepare(raw,fs,wanted=(self.bundle['detector'],)); p=d[self.bundle['detector']]
        if not len(p):
            self.relative_times=np.empty(0);self.subtypes=np.empty(0,dtype=int)
            return np.empty(0),np.empty(0),np.empty(0,dtype=bool)
        x=features(morph,p,symmetric=True); q=self.bundle['model'].predict_proba(x,num_threads=2)[:,1]
        flags=q>=self.bundle['threshold']; types=np.zeros(len(p),dtype=int)
        if np.any(flags): types[flags]=self.bundle['subtype_model'].predict(x[flags],num_threads=2)
        self.relative_times=p/FS; self.subtypes=types
        return self.relative_times,q,flags


class RapidV3:
    def __init__(self):self.bundle=joblib.load(OUT/'ecg_rapid_v3.joblib');self.reset()
    def reset(self):self.watermark=-math.inf
    def predict(self,raw,fs,start_sample):
        if len(raw)>30*fs:
            start_sample+=len(raw)-30*fs;raw=raw[-30*fs:]
        bad=np.flatnonzero(~np.isfinite(raw).all(axis=1))
        if len(bad):
            offset=int(bad[-1]+1);start_sample+=offset;raw=raw[offset:]
        if len(raw)<4*fs:return np.empty(0),np.empty(0),np.empty(0,dtype=bool)
        if np.any(np.std(raw[-2*fs:],axis=0)<1e-10):raise ValueError('Flat recent ECG')
        _,morph,d=prepare(raw,fs,rapid=True,wanted=(self.bundle['detector'],)); p=d[self.bundle['detector']]
        t=p/FS+start_sample/fs
        new=[]; last=self.watermark
        for i,v in enumerate(t):
            if v>last+.1:new.append(i);last=v
        if not new:return np.empty(0),np.empty(0),np.empty(0,dtype=bool)
        new=np.asarray(new); start=max(0,new[0]-10)
        x=features(morph,p[start:],rapid=True,symmetric=True)[new-start]
        q=self.bundle['model'].predict_proba(x,num_threads=2)[:,1];self.watermark=float(t[new[-1]])
        return t[new],q,q>=self.bundle['threshold']


class WristbandV3(WristbandStream):
    """Does not change V2; explicitly resolves preliminary events and session state."""
    def __init__(self,*,fs=125,use_new_ecg=True,use_new_bp=False,bp_calibration=None,bp_version=None):
        self.pending={}; self.sequence=0
        self.use_new_ecg=use_new_ecg
        engine=WristbandResearch('candidate')
        if use_new_ecg:engine.ecg=ConfirmationV3()
        bp_version=bp_version or ('v3' if use_new_bp else 'v2')
        if bp_version=='v3':
            from experiments_v3.bp_v3 import BPV3
            engine.bp=BPV3()
        elif bp_version=='v4':
            from experiments_bp_v4.bp_v4_runtime import BPV4
            engine.bp=BPV4()
        elif bp_version=='v4_hybrid':
            from experiments_bp_v4.bp_wave_model import BPV4Hybrid
            engine.bp=BPV4Hybrid()
        elif bp_version=='v4_selected':
            from experiments_bp_v4.selected_v4 import BPV4Selected
            engine.bp=BPV4Selected()
        elif bp_version!='v2':raise ValueError('Unknown BP model')
        super().__init__(fs=fs,engine=engine,enable_rapid=not use_new_ecg)
        if use_new_ecg:self.rapid=RapidV3();self.rapid_reason=None
        self.reset();self.bp_calibration=bp_calibration

    def reset(self):
        super().reset();self.pending.clear();self.sequence=0
        # A reset starts a new subject/session; require explicit recalibration.
        self.bp_calibration=None

    def _ecg(self):
        raw=self.buffer[:,:2]
        if len(raw)>=2*self.fs and np.any(np.std(raw[-2*self.fs:],axis=0)<1e-10):
            return self._event('ecg',status='UNAVAILABLE',reason='Flat recent ECG',beats=[],heart_rate_bpm=None,new_finalized_beat_count=0)
        event=super()._ecg()
        if self.use_new_ecg and event.get('beats'):
            bad=np.flatnonzero(~np.isfinite(raw).all(axis=1)); offset=int(bad[-1]+1) if len(bad) else 0
            origin=(self.buffer_start+offset)/self.fs
            times=self.engine.ecg.relative_times+origin
            for b in event['beats']:
                j=int(np.argmin(np.abs(times-b['time_seconds'])))
                b['research_beat_type']=CLASSES[int(self.engine.ecg.subtypes[j])]
                b['type_is_not_clinical_diagnosis']=True
        if self.use_new_ecg:event['model']='v3_confirmation'
        return event

    def _rapid_ecg(self):
        event=super()._rapid_ecg()
        if self.use_new_ecg:event['model']='v3_rapid'
        return event

    def feed_oxygen(self,sample_index,percent,signal_valid=None,*,now=None):
        index=self._index(sample_index)
        if self.expected_sample is not None and index>self.expected_sample+2*self.fs:
            raise ValueError('Oxygen timestamp is too far ahead of the ECG sample clock')
        if self.expected_sample is None and index>5*self.fs:
            raise ValueError('No synchronized device clock for this oxygen timestamp')
        return super().feed_oxygen(index,percent,signal_valid,now=now)

    def _resolve_all(self,reason):
        out=[self._event('ecg_preliminary_resolution',beat_id=k,time_seconds=b['time_seconds'],status='EXPIRED_UNCONFIRMED',reason=reason,alerts_enabled=False) for k,b in self.pending.items()]
        self.pending.clear(); return out

    def tick(self,*,now=None):
        out=super().tick(now=now)
        if any(e.get('status')=='STREAM_STALE' for e in out):out+=self._resolve_all('Stream stale')
        return out

    def feed_samples(self,*args,**kwargs):
        events=super().feed_samples(*args,**kwargs); resolution=[]
        for e in events:
            if e.get('status')=='SAMPLE_GAP':resolution+=self._resolve_all('Sample gap')
            if e['type']=='ecg_preliminary':
                for b in e['beats']:
                    self.sequence+=1; b['beat_id']=f'{self.session}:{self.sequence}'
                    self.pending[b['beat_id']]=dict(b)
            if e['type']=='ecg':
                for b in e['beats']:
                    t=b['time_seconds']
                    compatible=[(abs(t-p['time_seconds']),k) for k,p in self.pending.items() if abs(t-p['time_seconds'])<=.1]
                    if compatible:
                        _,k=min(compatible); prior=self.pending.pop(k); b['preliminary_id']=k
                        resolution.append(self._event('ecg_preliminary_resolution',beat_id=k,time_seconds=prior['time_seconds'],
                            status='CONFIRMED' if prior['preliminary_abnormal']==b['abnormal'] else 'REVISED',
                            final_abnormal=b['abnormal'],alerts_enabled=False))
        for k,p in list(self.pending.items()):
            t=p['time_seconds']; through=self.expected_sample/self.fs
            if t<self.last_final_time-.1 or through-t>35:
                del self.pending[k]
                resolution.append(self._event('ecg_preliminary_resolution',beat_id=k,time_seconds=t,
                    status='EXPIRED_UNCONFIRMED',reason='No matching final decision',alerts_enabled=False))
        return events+resolution


def main():
    """Explicit experimental JSONL interface; never redirects the V2 entry point."""
    import argparse,json,sys,time
    from pathlib import Path
    from queue import Queue,Empty
    from threading import Thread
    from wristband_stream import _read_lines
    p=argparse.ArgumentParser(description='Experimental V3 wristband; not clinically validated')
    p.add_argument('--fs',type=int,default=125);p.add_argument('--port');p.add_argument('--baud',type=int,default=460800)
    p.add_argument('--ecg',choices=['v2','v3'],default='v3');p.add_argument('--bp',choices=['v2','v3','v4','v4_hybrid','v4_selected'],default='v2')
    p.add_argument('--calibration',type=Path);args=p.parse_args()
    calibration=json.loads(args.calibration.read_text(encoding='utf-8')) if args.calibration else None
    s=WristbandV3(fs=args.fs,use_new_ecg=args.ecg=='v3',bp_version=args.bp,bp_calibration=calibration)
    if args.port:
        try:import serial
        except ImportError:p.error('USB serial mode requires pyserial or the Windows bridge')
        source=serial.Serial(args.port,args.baud,timeout=.25)
    else:source=sys.stdin
    q=Queue(maxsize=64);Thread(target=_read_lines,args=(source,q,bool(args.port)),daemon=True).start()
    def publish(events):
        for e in events:print(json.dumps(e,allow_nan=False),flush=True)
    publish([s._event('stream_status',status='EXPERIMENTAL_WAITING_FOR_DEVICE',ecg_model=args.ecg,bp_model=args.bp)])
    try:
        while True:
            try:kind,data,received=q.get(timeout=.25)
            except Empty:publish(s.tick());continue
            if kind=='end':
                publish(s._resolve_all('Input closed')+s._unavailable('Input closed',s.expected_sample));break
            if kind=='error':publish([s._event('error',reason=data)]);continue
            try:
                if data.strip():publish(s.feed_packet(json.loads(data),now=received))
            except (ValueError,TypeError,KeyError,OverflowError) as exc:publish([s._event('error',reason=str(exc))])
    except KeyboardInterrupt:pass
    finally:
        if args.port:source.close()


if __name__=='__main__':main()
