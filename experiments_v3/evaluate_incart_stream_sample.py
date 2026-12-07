"""Diagnostic streaming comparison on four fixed INCART patient clips.

The full INCART assessment is reported separately. This sample uses the first
five minutes of the first recording for subjects 1, 9, 17 and 25, without any
model or threshold changes. It is not an estimate for the entire database.
"""
import re,json,warnings,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import wfdb
from ecg_research_runtime import FS
from wristband_stream import WristbandStream
from experiments_v3.wristband_v3 import WristbandV3
from experiments_v3.data_v3 import OUT,DEVICE_FS,data_path,load_signals,references,aggregate
from experiments_v3.evaluate_v3_stream import score,timing


def run(record):
    warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
    raw,native_fs=load_signals('incartdb',record);raw=raw[:300*DEVICE_FS]
    length=int(np.ceil(len(raw)*FS/DEVICE_FS));outputs={}
    for name,s in [('v2',WristbandStream()),('v3',WristbandV3())]:
        early=[];fin=[];runtime=[]
        for i in range(0,len(raw),DEVICE_FS):
            part=raw[i:i+DEVICE_FS];t=time.perf_counter()
            for event in s.feed_samples(i,part[:,0],part[:,1],now=(i+len(part))/DEVICE_FS):
                if event['type']=='ecg':fin.extend(event['beats'])
                elif event['type']=='ecg_preliminary':early.extend(event['beats'])
            runtime.append(time.perf_counter()-t)
        outputs[name]=(fin,early,s.engine.ecg.bundle['threshold'],s.rapid.bundle['threshold'],runtime)
    refs,labels,_=references('incartdb',record,native_fs,length)
    result={}
    for name,(fin,early,ft,rt,compute) in outputs.items():
        a,fd=score(fin,refs,labels,length,ft,False);b,rd=score(early,refs,labels,length,rt,True)
        result[name]=dict(confirmation=a,rapid=b,fd=fd,rd=rd,compute=compute)
    return record,result


def main():
    patients={}
    for f in sorted(data_path('incartdb').glob('*.hea')):
        header=wfdb.rdheader(str(f.with_suffix('')))
        for comment in header.comments:
            m=re.fullmatch(r'patient\s+(\d+)',comment.strip(),re.I)
            if m:patients.setdefault(int(m.group(1)),f.stem)
    chosen=[patients[i] for i in (1,9,17,25)]; print('Fixed diagnostic clips:',chosen,flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run,r) for r in chosen]
        for f in as_completed(tasks):
            record,res=f.result();rows.append((record,res));print('Stream compared',record,flush=True)
    result={}
    for name in ('v2','v3'):
        result[name]=dict(confirmation=aggregate([r[name]['confirmation'] for _,r in rows]),rapid=aggregate([r[name]['rapid'] for _,r in rows]),
                          rapid_delay=timing(np.concatenate([r[name]['rd'] for _,r in rows])),packet_compute=timing(np.concatenate([r[name]['compute'] for _,r in rows])))
    (OUT/'incart_stream_sample_v3.json').write_text(json.dumps(dict(records=chosen,clip_seconds=300,metrics=result,
        note='Fixed diagnostic subset only, not the complete INCART database.'),indent=2),encoding='utf-8')
    print('INCART stream sample',[(k,round(v['confirmation']['strict_end_to_end_accuracy']*100,2),round(v['rapid']['strict_end_to_end_accuracy']*100,2)) for k,v in result.items()],flush=True)


if __name__=='__main__':main()
