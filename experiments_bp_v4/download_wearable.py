"""Fetch only fixed short resting clips from the public PTT-PPG dataset.

No record is selected using its BP value. Start/end cuff readings are near,
not necessarily simultaneous with, the selected waveform clips.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import re
import numpy as np
from scipy.signal import resample_poly
import wfdb

PN='pulse-transit-time-ppg/1.1.0'
DEST=Path('datasets/bp_wearable_external')


def one(subject):
    name=f's{subject}_sit';out=DEST/f'{name}.npz'
    if out.is_file():return name,'cached'
    h=wfdb.rdheader(name,pn_dir=PN);fs=int(h.fs);n=h.sig_len
    channels=[h.sig_name.index('ecg'),h.sig_name.index('pleth_1')]
    intervals=((5*fs,13*fs),(n-13*fs,n-5*fs));data=[]
    for a,b in intervals:
        r=wfdb.rdrecord(name,pn_dir=PN,channels=channels,sampfrom=a,sampto=b)
        from math import gcd
        d=gcd(fs,125);wave=resample_poly(r.p_signal,125//d,fs//d,axis=0).astype(np.float32)
        if wave.shape!=(1000,2):raise ValueError('Unexpected clip size')
        data.append(wave)
    metadata=' '.join(h.comments)
    bp=[]
    for key in ('bp_sys_start','bp_dia_start','bp_sys_end','bp_dia_end'):
        m=re.search(r'<'+key+r'>:\s*(\d+(?:\.\d+)?)',metadata)
        if not m:raise ValueError('Missing reference field')
        bp.append(float(m.group(1)))
    np.savez_compressed(out,start=data[0],end=data[1],bp=np.asarray(bp).reshape(2,2),subject=subject,fs=125)
    return name,'saved'


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(one,i):i for i in range(1,23)}
        for f in as_completed(tasks):
            try:print(*f.result(),flush=True)
            except Exception as e:print('Subject',tasks[f],'download failed',type(e).__name__,flush=True)


if __name__=='__main__':main()
