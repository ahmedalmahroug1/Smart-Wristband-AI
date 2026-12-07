"""Small external wearable/finger-sensor cuff-reference diagnostic test."""
import json,warnings
import numpy as np
from ecg_research_runtime import ROOT
from wristband_unified import CardiaBloodPressure
from experiments_v3.bp_v3 import BPV3
from experiments_bp_v4.bp_v4_runtime import BPV4,OUT
from experiments_bp_v4.download_wearable import DEST
from smart_wristband_v2 import _regression_metrics


def values(out):return [out['systolic_mmHg'],out['diastolic_mmHg']]


def main():
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    models={'v2':CardiaBloodPressure(ROOT/'models_v2'),'v3':BPV3(),'v4':BPV4()}
    if (OUT/'bp_wave_v4.pt').is_file():
        from experiments_bp_v4.bp_wave_model import BPV4Hybrid
        models['v4_hybrid']=BPV4Hybrid()
    if (OUT/'bp_delta_v4.joblib').is_file() and (OUT/'bp_wave_v4.pt').is_file():
        from experiments_bp_v4.selected_v4 import BPV4Selected
        models['v4_selected']=BPV4Selected()
    rows=[]
    for file in sorted(DEST.glob('s*_sit.npz')):
        r=np.load(file);subject=int(r['subject']);refs=r['bp'];s,e=r['start'],r['end'];pred={};cal={}
        for name,model in models.items():
            p=[]
            for wave in (s,e):
                try:p.append(values(model.estimate(wave[:,0],wave[:,1],fs=125)))
                except ValueError:p.append(None)
            pred[name]=p
            try:
                c=model.calibrate_from_cuff(s[:,0],s[:,1],float(refs[0,0]),float(refs[0,1]),fs=125)
                cal[name]=values(model.estimate(e[:,0],e[:,1],fs=125,bp_calibration=c))
            except ValueError:cal[name]=None
        rows.append(dict(subject=subject,refs=refs.tolist(),uncal=pred,cal=cal))
    report=dict(mode='RESEARCH_DIAGNOSTIC_ONLY',dataset='PhysioNet Pulse Transit Time PPG 1.1.0',attempted_subjects=22,
                downloaded_subjects=len(rows),coverage={},common_uncalibrated={},common_calibrated={},rows=rows,
                note='Healthy volunteers sitting; fixed 8-second clips near activity start/end; actual cuff readings at start/end, not guaranteed simultaneous. No model fitted or tuned here.')
    common=[];calcommon=[]
    for r in rows:
        for i in (0,1):
            if all(r['uncal'][n][i] is not None for n in models):common.append((r,i))
        if all(r['cal'][n] is not None for n in models):calcommon.append(r)
    report['common_uncalibrated_windows']=len(common);report['common_calibrated_subjects']=len(calcommon)
    for name in models:
        report['coverage'][name]=dict(uncalibrated_windows=sum(x is not None for r in rows for x in r['uncal'][name]),calibrated_subjects=sum(r['cal'][name] is not None for r in rows))
        if common:
            report['common_uncalibrated'][name]={t:_regression_metrics(np.asarray([r['refs'][i][j] for r,i in common]),np.asarray([r['uncal'][name][i][j] for r,i in common])) for j,t in enumerate(('SBP','DBP'))}
        if calcommon:
            report['common_calibrated'][name]={t:_regression_metrics(np.asarray([r['refs'][1][j] for r in calcommon]),np.asarray([r['cal'][name][j] for r in calcommon])) for j,t in enumerate(('SBP','DBP'))}
    if calcommon:
        report['common_calibrated']['reference_only']={t:_regression_metrics(np.asarray([r['refs'][1][j] for r in calcommon]),np.asarray([r['refs'][0][j] for r in calcommon])) for j,t in enumerate(('SBP','DBP'))}
    (OUT/'wearable_external_v4.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for mode in ('common_uncalibrated','common_calibrated'):
        print(mode,[(k,round(v['SBP']['MAE_mmHg'],2),round(v['DBP']['MAE_mmHg'],2)) for k,v in report[mode].items()],flush=True)
    print('Coverage',report['coverage'],'common',len(common),len(calcommon),flush=True)


if __name__=='__main__':main()
