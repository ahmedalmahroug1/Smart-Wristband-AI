"""Validation-selected V4 candidate: waveform blend and reference delta head."""
import joblib
from experiments_bp_v4.bp_wave_model import BPV4Hybrid
from experiments_bp_v4.train_delta_v4 import DELTA_PATH,predict_delta_refined


class BPV4Selected(BPV4Hybrid):
    def __init__(self):
        super().__init__();self.delta=joblib.load(DELTA_PATH)
    def _predict_calibration(self,x,ref,bp,target):
        return predict_delta_refined(self.bundle,self.delta,x,ref,bp,target)
    def estimate(self,*args,**kwargs):
        out=super().estimate(*args,**kwargs);out['model']='bp_v4_selected';return out
