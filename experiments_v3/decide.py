"""Apply the predeclared retention rules; never silently replace V2."""
import json
from ecg_research_runtime import ROOT
from experiments_v3.data_v3 import OUT
from release_integrity import matches_release


def main():
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    stream=read(OUT/'streaming_evaluation_v3.json'); offline=read(OUT/'ecg_evaluation_v3.json'); bp=read(OUT/'bp_evaluation_v3.json')
    old=read(ROOT/'models_v2'/'ecg_improvement'/'dual_stream_evaluation.json')
    checks={}
    for newkey,oldkey in [('historical_five','historical_five_records'),('historical_seven','historical_seven_records')]:
        for stage,oldstage in [('confirmation','confirmation'),('rapid','preliminary')]:
            a=stream[newkey][stage]['strict_end_to_end_accuracy'];b=old[oldkey][oldstage]['strict_end_to_end_accuracy']
            checks[newkey+'_'+stage]=dict(passed=a>=b,v2=b,v3=a)
    ext=offline['blind_incart'];a,b=ext['v3'],ext['v2']
    checks['independent_external']=dict(passed=a['macro_f1_strict']>b['macro_f1_strict'] and a['abnormal_sensitivity']>=b['abnormal_sensitivity']-.02,
        v2_macro_f1=b['macro_f1_strict'],v3_macro_f1=a['macro_f1_strict'],v2_sensitivity=b['abnormal_sensitivity'],v3_sensitivity=a['abnormal_sensitivity'])
    for target in ('SBP','DBP'):
        a=bp['common_segment_test']['v3'][target]['MAE_mmHg'];b=bp['common_segment_test']['v2'][target]['MAE_mmHg']
        checks['bp_'+target]=dict(passed=a<b,v2=b,v3=a)
    checks['bp_coverage']=dict(passed=bp['coverage_v3']>=bp['coverage_v2']-.02*bp['test_attempted'],v2=bp['coverage_v2'],v3=bp['coverage_v3'])
    delay=stream['historical_seven']['rapid_delay_seconds'];compute=stream['historical_seven']['packet_compute_seconds']
    checks['real_time']=dict(passed=delay['p95']<=2 and compute['p95']<1,delay_p95=delay['p95'],compute_p95=compute['p95'])
    files=('models_v2/ecg_improvement/ecg_candidate.joblib',
           'models_v2/ecg_improvement/ecg_rapid.joblib','models_v2/bp_model.joblib')
    unchanged=all(matches_release(f) for f in files)
    passed=all(v['passed'] for v in checks.values())
    result=dict(full_candidate_passed=passed,active_release='V2_UNCHANGED',v2_weights_match_release_manifest=unchanged,
                checks=checks,clinical_or_hardware_validation=False,
                action='Eligible for explicit experimental handoff' if passed else 'Retain V2; preserve V3 artifacts for research')
    (OUT/'retention_decision.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
