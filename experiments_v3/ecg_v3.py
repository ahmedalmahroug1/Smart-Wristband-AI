"""V3 two-lead detector and label-safe beat feature candidates.

Experiments are independent of the deployed V2 model. Both ECG leads are
refined against their own waveform. Candidate fusion and feature design are
selected on validation records only.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, firwin, fftconvolve
from math import gcd

from ecg_research_runtime import FS, BEFORE, AFTER, TOL, detect_cardia, match_peaks, refine, beat_features
from rapid_ecg_runtime import rapid_features, RIGHT_GUARD

CLASSES = ("N_family", "supraventricular", "ventricular", "fusion", "paced")
SYMBOL_CLASS = {s:i for i,group in enumerate(("NLRejBn", "AaJS", "VEr", "F", "/f")) for s in group}
UNKNOWN = set("Q?")  # unclassifiable beat; never train as a proven abnormal beat
# ! is a non-beat flutter wave, not a QRS reference.
DETECTORS = ("cardia_agreement", "cardia_quality", "cardia_union", "xqrs_agreement",
             "xqrs_quality", "xqrs_union_corroborated", "hybrid_quality")
_NARROW = butter(3, (5, 15), btype="bandpass", fs=FS, output="sos")
_MORPH = butter(3, (.5, 45), btype="bandpass", fs=FS, output="sos")
_RAPID_FIR = firwin(121, (.5,45), pass_zero=False,fs=FS).astype(np.float32)


def resample(raw, source_fs, target_fs):
    raw = np.asarray(raw, dtype=np.float32)
    if source_fs == target_fs:
        return raw
    d = gcd(int(source_fs), int(target_fs))
    return resample_poly(raw, int(target_fs)//d, int(source_fs)//d, axis=0).astype(np.float32)


def _band(raw,sos):
    return sosfiltfilt(sos,raw,axis=0).astype(np.float32)


def _quality(narrow, peaks):
    """Relative QRS energy and interval plausibility; no reference labels."""
    if len(peaks)<3: return 0.0
    amps = np.abs(narrow[peaks])
    floor = max(float(np.median(np.abs(narrow))),1e-7)
    ratio = float(np.median(amps))/floor
    rr=np.diff(peaks)/FS
    plausible=float(np.mean((rr>=.25)&(rr<=2.5)))
    return ratio * (.25+.75*plausible)


def _agreement(a,b):
    m=match_peaks(a,b)
    paired=[int(round((int(a[i])+int(b[j]))/2)) for i,j in m.items()]
    am=set(m); bm=set(m.values())
    return paired, a[[i for i in range(len(a)) if i not in am]], b[[i for i in range(len(b)) if i not in bm]]


def _corroborated(candidates, other):
    if not len(candidates) or not len(other): return np.empty(0,dtype=np.int64)
    ids=match_peaks(candidates,other)
    return candidates[list(ids)]


def _merge(*arrays):
    # Suppress duplicate close detections without imposing a nominal heart rate.
    p=np.sort(np.asarray([int(x) for a in arrays for x in a],dtype=np.int64))
    if not len(p): return p
    groups=[[int(p[0])]]
    for q in p[1:]:
        if q-groups[-1][-1]<=int(.12*FS): groups[-1].append(int(q))
        else: groups.append([int(q)])
    return np.asarray([int(round(np.median(g))) for g in groups],dtype=np.int64)


def detector_variants(sig, *, right_guard=AFTER, wanted=None):
    wanted=set(DETECTORS if wanted is None else wanted)
    narrow=_band(sig,_NARROW); families={}; quality={}
    need_x=any(n.startswith("xqrs") or n=="hybrid_quality" for n in wanted)
    if need_x:
        from wfdb.processing import xqrs_detect
    for family in ("cardia","xqrs") if need_x else ("cardia",):
        positions=[]; scores=[]
        for lead in range(2):
            if np.std(sig[:,lead])<1e-9:
                p=np.empty(0,dtype=np.int64)
            else:
                try:
                    raw=detect_cardia(sig[:,lead]) if family=="cardia" else xqrs_detect(sig=sig[:,lead].astype(float),fs=FS,verbose=False)
                    p=refine(raw,narrow[:,lead])
                    p=p[(p>=BEFORE)&(p+right_guard<=len(sig))]
                except (ValueError,RuntimeError): p=np.empty(0,dtype=np.int64)
            positions.append(p); scores.append(_quality(narrow[:,lead],p))
        families[family]=positions; quality[family]=scores
    out={}
    for family,(a,b) in families.items():
        paired,only_a,only_b=_agreement(a,b)
        better=0 if quality[family][0]>=quality[family][1] else 1
        # Both channels can contribute unmatched high-quality beats. In a
        # disagreement, the more reliable signal is preferred.
        if family+"_agreement" in wanted: out[family+"_agreement"]=_merge(paired)
        if family+"_quality" in wanted:
            out[family+"_quality"]=_merge(paired,only_a if better==0 else only_b)
        if family=="cardia" and "cardia_union" in wanted:
            out["cardia_union"]=_merge(paired,only_a,only_b)
        if family=="xqrs" and "xqrs_union_corroborated" in wanted:
            ca,cb=families["cardia"]
            out["xqrs_union_corroborated"]=_merge(paired,_corroborated(only_a,ca),_corroborated(only_b,cb))
        if family=="xqrs" and "hybrid_quality" in wanted:
            ca,cb=families["cardia"]
            strong=only_a if better==0 else only_b
            weak=only_b if better==0 else only_a
            support=cb if better==0 else ca
            out["hybrid_quality"]=_merge(paired,strong,_corroborated(weak,support))
    return out


def prepare(raw, fs, *, rapid=False, wanted=None):
    sig=resample(raw,fs,FS)
    if sig.ndim!=2 or sig.shape[1]!=2 or not np.isfinite(sig).all():
        raise ValueError("Two finite synchronized ECG channels required")
    return sig,rapid_morph(sig) if rapid else _band(sig,_MORPH),detector_variants(sig,right_guard=RIGHT_GUARD if rapid else AFTER,wanted=wanted)


def rapid_morph(sig):
    # Fixed filter support: 60 subsequent 360-Hz samples, within the 0.7-s
    # waveform guard even for the post-R morphology features.
    return fftconvolve(sig,_RAPID_FIR[:,None],mode='same',axes=0).astype(np.float32)


def features(morph, pos, *, rapid=False, symmetric=False):
    x=rapid_features(morph,pos) if rapid else beat_features(morph,pos)
    if not len(x) or not symmetric: return x
    # Each original feature function writes its RR block, then exactly two
    # same-length waveform blocks. Sorting feature pairs yields lead-order
    # invariant inputs while retaining each pair's extrema.
    rhythm=13 if rapid else 18
    half=(x.shape[1]-rhythm)//2
    a,b=x[:,rhythm:rhythm+half],x[:,rhythm+half:]
    assert a.shape==b.shape
    return np.concatenate((x[:,:rhythm],np.minimum(a,b),np.maximum(a,b)),axis=1)
