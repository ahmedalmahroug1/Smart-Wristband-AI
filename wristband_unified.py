"""Single host-side entry point for ECG, BP and SpO2 research monitoring."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ecg_research_runtime import ROOT, ResearchECG, LegacyFusionTCN
from oxygen_monitor import assess_spo2

from bp_adapter_v2 import CardiaBloodPressure

MODEL_DIR = ROOT / "models_v2" / "ecg_improvement"


class WristbandResearch:
    def __init__(self, ecg_model="selected"):
        if ecg_model == "selected":
            selection = MODEL_DIR / "selection.json"
            ecg_model = json.loads(selection.read_text(encoding="utf-8"))["selected"] if selection.exists() else "legacy"
        if ecg_model not in {"candidate", "legacy"}:
            raise ValueError("Unknown ECG model")
        self.model_name = ecg_model
        self.ecg = ResearchECG(MODEL_DIR / "ecg_candidate.joblib") if ecg_model == "candidate" else LegacyFusionTCN()
        self.bp = CardiaBloodPressure(ROOT / "models_v2")

    def predict(self, ecg_channel_1, ecg_channel_2, ppg=None, *, fs=125, bp_calibration=None,
                spo2_percent=None, spo2_signal_valid=None):
        lead1 = np.asarray(ecg_channel_1, dtype=np.float32)
        lead2 = np.asarray(ecg_channel_2, dtype=np.float32)
        if lead1.ndim != 1 or lead2.ndim != 1 or len(lead1) != len(lead2):
            raise ValueError("Expected two synchronized, equal-length ECG channels")
        if not isinstance(fs,(int,np.integer)) or fs <= 0:
            raise ValueError("Sampling rate must be a positive integer")
        oxygen = self.oxygen_reading(spo2_percent, signal_valid=spo2_signal_valid)
        # Allow a usable ECG report when BP signal is absent, and vice versa.
        try:
            if len(lead1) < 8*fs:
                raise ValueError("At least eight seconds of synchronized ECG are required")
            times, prob, flags = self.ecg.predict(np.column_stack([lead1,lead2]), fs)
            # Neighboring beats used by the candidate need 9 future and 9
            # past detections; do not present those boundary scores as final.
            if self.model_name == "candidate":
                eligible = np.arange(len(times))
                finalized=(eligible>=9)&(eligible<len(times)-9)
            else:
                finalized=np.ones(len(times), dtype=bool)
            ecg = {"status": "RESEARCH_BEAT_CLASSIFICATION" if len(times) else "NO_BEATS_DETECTED",
                   "model":self.model_name,
                   "detected_beat_count":int(len(times)),
                   "finalized_beat_count":int(finalized.sum()),
                   "beats":[{"time_seconds":round(float(t),4),"abnormal_probability":float(p),
                             "abnormal":bool(f) if done else None,"provisional":not bool(done)}
                            for t,p,f,done in zip(times,prob,flags,finalized)]}
        except ValueError as e:
            ecg={"status":"UNAVAILABLE","reason":str(e),"model":self.model_name,"beats":[]}
        if ppg is None:
            pressure={"status":"UNAVAILABLE","reason":"Synchronized PPG was not supplied","alerts_enabled":False}
        else:
            try:
                ppg=np.asarray(ppg,dtype=np.float32)
                if ppg.ndim!=1 or len(ppg)!=len(lead1):
                    raise ValueError("PPG must be aligned with both ECG channels")
                pressure=self.bp.estimate(lead1,ppg,lead2,fs=fs,bp_calibration=bp_calibration)
            except (ValueError,KeyError) as e:
                pressure={"status":"UNAVAILABLE","reason":str(e),"alerts_enabled":False}
        return {"mode":"RESEARCH_ONLY","sampling_rate_hz":int(fs),"duration_seconds":len(lead1)/fs,
                "ECG":ecg,"blood_pressure":pressure,"oxygen_saturation":oxygen,
                "note":"ECG and BP are research estimates. SpO2 advisory uses a supplied sensor reading, "
                       "not a validated emergency diagnosis or automatic emergency dispatch."}

    @staticmethod
    def oxygen_reading(spo2_percent=None, *, signal_valid=None):
        """Independent path for each current, steady pulse oximeter reading."""
        return assess_spo2(spo2_percent, signal_valid=signal_valid)

    def calibrate_from_cuff(self, ecg_channel_1, ecg_channel_2, ppg, sbp, dbp, *, fs=125):
        return self.bp.calibrate_from_cuff(ecg_channel_1,ppg,sbp,dbp,ecg_channel_2,fs=fs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Read synchronized ECG and optional PPG/SpO2 CSV data")
    parser.add_argument("csv",type=Path)
    parser.add_argument("--fs",type=int,default=125)
    parser.add_argument("--model",choices=("selected","candidate","legacy"),default="selected")
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--spo2",type=float,help="Current SpO2 sensor reading in percent (overrides CSV)")
    quality_group=parser.add_mutually_exclusive_group()
    quality_group.add_argument("--spo2-valid",dest="spo2_valid",action="store_true",help="Sensor confirms a stable, valid signal")
    quality_group.add_argument("--spo2-invalid",dest="spo2_valid",action="store_false",help="Sensor reports an unreliable signal")
    parser.set_defaults(spo2_valid=None)
    args=parser.parse_args()
    import pandas as pd
    data=pd.read_csv(args.csv)
    calibration=json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
    spo2 = args.spo2
    spo2_valid = args.spo2_valid
    if spo2 is None and "spo2_percent" in data and len(data):
        spo2 = data.spo2_percent.iloc[-1]  # no silent forward fill of a stale reading
        if spo2_valid is None and "spo2_valid" in data:
            spo2_valid = data.spo2_valid.iloc[-1]
    engine=WristbandResearch(args.model)
    result=engine.predict(data.ecg_1.to_numpy(),data.ecg_2.to_numpy(),
                          data.ppg.to_numpy() if "ppg" in data else None,
                          fs=args.fs,bp_calibration=calibration,spo2_percent=spo2,
                          spo2_signal_valid=spo2_valid)
    print(json.dumps(result,indent=2,ensure_ascii=False))
