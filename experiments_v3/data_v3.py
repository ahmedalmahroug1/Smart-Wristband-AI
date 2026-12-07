"""Fixed record-level partitions and explicit reference handling for V3."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import wfdb

from ecg_research_runtime import ROOT, FS, BEFORE, AFTER, match_peaks
from train_ecg_improvement import TEST, VALIDATION, COMPARISON, counts, metric
from experiments_v3.ecg_v3 import SYMBOL_CLASS, UNKNOWN, resample

OUT=ROOT/'experiments_v3'/'artifacts'
DEVICE_FS=125
DATA=ROOT/'datasets'


def data_path(dataset):
    d=DATA/dataset
    if dataset=='nstdb' and (d/'mit-bih-noise-stress-test-database-1.0.0').is_dir():
        return d/'mit-bih-noise-stress-test-database-1.0.0'
    return d/'files' if (d/'files').is_dir() else d


def partitions():
    mit=sorted(p.stem for p in (DATA/'mitdb').glob('*.hea'))
    sv=sorted(p.stem for p in (DATA/'svdb_external').glob('*.hea'))
    assert len(mit)==48 and len(sv)==78
    svval=set(sv[::6])
    assert len(svval)==13
    # SVDB was used in prior evaluations; it is explicitly additional
    # development data here. INCART (a distinct database) is held out in full.
    train=[('mitdb',x) for x in mit if x not in TEST|VALIDATION]
    train += [('svdb_external',x) for x in sv if x not in svval]
    val=[('mitdb',x) for x in sorted(VALIDATION)]+[('svdb_external',x) for x in sorted(svval)]
    test=[('mitdb',x) for x in sorted(TEST)]
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    assert ('mitdb','201') in train and ('mitdb','202') in train
    return train,val,test


def load_signals(dataset,record):
    path=data_path(dataset)/record
    h=wfdb.rdheader(str(path))
    if dataset=='incartdb':
        names=[s.upper() for s in h.sig_name]
        leads=[names.index('II'),names.index('V1')]
    else: leads=[0,1]
    rec=wfdb.rdrecord(str(path),channels=leads)
    raw=resample(rec.p_signal,int(rec.fs),DEVICE_FS)
    return raw, int(h.fs)


def references(dataset,record,native_fs,length, *, start360=0, end360=None):
    # Called after detection/feature extraction. The annotation is never a model input.
    ann=wfdb.rdann(str(data_path(dataset)/record),'atr')
    rows=[(int(round(int(p)*FS/native_fs)),SYMBOL_CLASS.get(s,-1),s)
          for p,s in zip(ann.sample,ann.symbol) if s in SYMBOL_CLASS or s in UNKNOWN]
    p=np.asarray([r[0] for r in rows],dtype=np.int64)
    y=np.asarray([r[1] for r in rows],dtype=np.int64)
    symbols=np.asarray([r[2] for r in rows])
    stop=length if end360 is None else end360
    keep=(p>=start360+BEFORE)&(p+AFTER<=stop)
    return p[keep]-start360,y[keep],symbols[keep]


def binary_counts(refs,classes,det,prob,threshold):
    # Unknown Q/? beats are not counted as either normal or abnormal, and a
    # matching detection is ignored for the binary classification score.
    m=match_peaks(refs,det)
    ignored={j for i,j in m.items() if classes[i]<0}
    known=np.flatnonzero(classes>=0)
    ids=np.asarray([j for j in range(len(det)) if j not in ignored],dtype=int)
    p=det[ids]; q=np.asarray(prob)[ids]
    row=dict(labels=(classes[known]>0).astype(int),variants={'v3':dict(positions=p,matches=match_peaks(refs[known],p))})
    return counts(row,'v3',q,threshold)


def aggregate(items):
    return metric({k:sum(x[k] for x in items) for k in items[0]})
