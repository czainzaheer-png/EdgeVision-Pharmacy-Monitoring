"""Calibrate a faster VideoMAE inference profile against real local video windows.

A once-per-machine benchmark: reference full-model inference and optimized
inference are compared on the same real clips; no synthetic scores are used.
The original private model is never overwritten or uploaded.
"""
from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime
import gc
import json
import math
import os
import statistics
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from src import fast_activity as fast
from src import activity_model as ai
from src.review_engine import segments,sample16,video_info
from src.pipeline import frozen_clip
from src.alert_manager import DEFAULT

ROOT=Path(__file__).resolve().parent
TARGET=1.5   # leave headroom in each 2s playback interval for decode/people/UI

def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def sources():
    files=list((ROOT/'Demo Videos').glob('*.mp4'))+list((ROOT/'Blind Test').glob('*/*.mp4'))
    files=sorted(p for p in files if not p.name.startswith('00'))
    chosen=[]
    for name in ('Fighting','Robbery','Normal'):
        matches=[p for p in files if name.lower() in str(p.relative_to(ROOT)).lower()]
        matches.sort(key=lambda p:('full' in p.stem.lower(),len(str(p)),str(p)))
        if matches:chosen.append((matches[0],name))
    if not any(hint=='Normal' for _,hint in chosen):
        archive=ROOT/'Demo Videos'/'EdgeVision Retail CCTV - recorded sample.mp4'
        if archive.is_file() and archive not in {x[0] for x in chosen}:
            chosen.append((archive,'Archived Normal suggestion'))
    if len(chosen)<3:
        fallback=[p for p in files if p not in {x[0] for x in chosen}]
        for p in fallback[:3-len(chosen)]:chosen.append((p,'Unverified'))
    return chosen


def source_window(path,hint):
    raw=path.read_bytes()
    duration=video_info(raw)['duration'] or 0
    if hint=='Fighting' and path.name.lower()=='02 - fighting.mp4' and duration>=6:
        target=4.
    elif hint=='Archived Normal suggestion':
        import hashlib
        from src.review_runtime import read_saved
        rows,_=read_saved(hashlib.sha256(raw).hexdigest())
        normal=[r for r in rows if r['candidate']=='Normal']
        if normal:
            strong=[r for r in normal if r['score']>=.90]
            target=(strong[0] if strong else max(normal,key=lambda r:r['score']))['start']
        else:target=max(0.,math.floor((duration/2)/2)*2.)
    else:target=max(0.,math.floor((duration/2)/2)*2.)
    nearest=None;distance=float('inf')
    for s in segments(raw):
        if len(s.frames)<2 or frozen_clip(s.frames):continue
        diff=abs(s.start-target)
        if diff<distance:
            nearest=s;distance=diff
        if s.start>=target+4 and nearest is not None:break
    if nearest is None:raise ValueError('No moving video window')
    return {'file':str(path.relative_to(ROOT)),'hint':hint,'start':nearest.start,'end':nearest.end,
            'frames':sample16(nearest.frames)}


def describe(scores,elapsed):
    scores=np.asarray(scores,dtype=float)
    index=int(scores.argmax())
    return {'class':ai.LABELS[index],'score':float(scores[index]),
            'seconds':round(float(elapsed),4),'scores':scores.tolist()}


def compare(reference, result):
    """Require the same top class and threshold decision on each tested clip."""
    same=reference['class']==result['class']
    limit=DEFAULT['limits'][reference['class']]
    threshold_agree=(reference['score']>=limit)==(result['score']>=limit) if same else False
    return bool(same and threshold_agree)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--force',action='store_true',help='Benchmark again even if an approved profile exists')
    args=parser.parse_args()
    existing=fast.profile()
    if existing and not args.force:
        print('Previously calibrated CPU profile:',existing['id'], 'worst measured seconds:',existing['max_seconds'],flush=True)
        return 0
    report={'status':'Running','started':datetime.now().isoformat(timespec='seconds'),
            'identity':fast.identity(),'notes':'Comparison to original model outputs on identical local windows. File-name hints are not independently annotated ground truth. Small sample, not general accuracy.',
            'target_seconds':TARGET,'reference':[],'profiles':[]}
    write_json(fast.REPORT,report)
    try:
        import torch
        paths=sources()
        if not paths:raise RuntimeError('No compatible local CCTV demo videos found for calibration')
        samples=[]
        for path,hint in paths:
            try:samples.append(source_window(path,hint))
            except Exception as exc:print('Skipped',path.name,':',exc,flush=True)
        if not samples:raise RuntimeError('No decodable moving video windows')
        threads=max(1,min(4,(os.cpu_count() or 2)//2))
        print('Loading verified local model once. Original model will not be altered.',flush=True)
        processor,model=fast.load_original(threads)
        # Evaluate sparse/fused exact implementation after a full-precision reference.
        # The 98-second original inference makes this one-time calibration take several minutes.
        for i,s in enumerate(samples,1):
            print(f"Reference {i}/{len(samples)}: {s['file']} {s['start']:.1f}–{s['end']:.1f}s. Original CPU pass may take ~100 seconds.",flush=True)
            score,_,elapsed=fast.predict_with(processor,model,s['frames'])
            item={k:v for k,v in s.items() if k!='frames'};item.update(describe(score,elapsed))
            report['reference'].append(item);write_json(fast.REPORT,report)
            print('Reference:',item['class'],f"{item['score']:.1%}",f"{elapsed:.2f}s",flush=True)
        print('Preparing fused attention + dynamic INT8 CPU weights (memory only)...',flush=True)
        fast.fuse_attention(model)
        quantized=True
        try:model,engine=fast.quantize(model)
        except Exception as exc:
            print('INT8 unavailable, testing sparse FP32 instead:',exc,flush=True)
            del model;gc.collect()
            processor,model=fast.load_original(threads);fast.fuse_attention(model)
            quantized=False;engine=None
        # Warm up kernels and choose threads on this laptop with a real clip.
        timings=[]
        for n in sorted({threads,max(1,min(2,os.cpu_count() or 2)),max(1,min(4,os.cpu_count() or 2))}):
            torch.set_num_threads(n)
            try:
                fast.predict_with(processor,model,samples[0]['frames'],fast.PROFILES[0])
                _,_,elapsed=fast.predict_with(processor,model,samples[0]['frames'],fast.PROFILES[0])
                timings.append((elapsed,n))
                print('Thread trial:',n,'threads',f'{elapsed:.3f}s',flush=True)
            except Exception as exc:print('Thread trial failed:',n,exc,flush=True)
        if not timings:raise RuntimeError('No optimized inference thread configuration ran')
        threads=min(timings)[1];torch.set_num_threads(threads)
        report['threads']=threads;report['quantized']=quantized;report['engine']=engine
        for p in fast.PROFILES:
            print('Testing profile',p['id'],'on',len(samples),'same real windows...',flush=True)
            outcomes=[]
            try:
                # Warm-up first. Do not count model upload/loading time as per-window inference.
                fast.predict_with(processor,model,samples[0]['frames'],p)
                for s,ref in zip(samples,report['reference']):
                    scores,_,elapsed=fast.predict_with(processor,model,s['frames'],p)
                    item=describe(scores,elapsed)
                    item['matches_reference']=compare(ref,item)
                    outcomes.append(item)
                    print(' ',s['hint'],item['class'],f"{item['score']:.1%}",f"{elapsed:.3f}s",'match' if item['matches_reference'] else 'DIFFERS',flush=True)
                worst=max(x['seconds'] for x in outcomes)
                agreements=sum(x['matches_reference'] for x in outcomes)
                entry=dict(p,results=outcomes,max_seconds=worst,median_seconds=statistics.median(x['seconds'] for x in outcomes),matches=agreements,total=len(outcomes))
                entry['realtime_target_met']=worst<=TARGET
                # Require real reference outputs for all three key classes: Normal, Fighting, Robbery.
                # This is only a conservative regression gate, not a claim of accuracy.
                entry['approved']=len(outcomes)>=3 and agreements==len(outcomes) and {'Normal','Fighting','Robbery'}.issubset({x['class'] for x in report['reference']}) and entry['median_seconds'] < .8*statistics.median(x['seconds'] for x in report['reference'])
                report['profiles'].append(entry)
            except Exception as exc:
                report['profiles'].append(dict(p,error=f'{type(exc).__name__}: {exc}'))
                print('Profile failed:',exc,flush=True)
            write_json(fast.REPORT,report)
        valid=[p for p in report['profiles'] if 'max_seconds' in p]
        if not valid:raise RuntimeError('All optimized inference profiles failed')
        approved=[p for p in valid if p['approved']]
        best=min(approved or valid,key=lambda p:p['max_seconds'])
        chosen={k:best[k] for k in ('id','grid','selection','max_seconds','median_seconds','matches','total','approved','realtime_target_met')}
        chosen.update(identity=fast.identity(),threads=threads,quantized=quantized,engine=engine,
                      reference_classes=sorted({x['class'] for x in report['reference']}),
                      calibration_time=datetime.now().isoformat(timespec='seconds'))
        # Measure the selected prediction profile concurrently with actual person
        # detection, when the local person model is present. Decoding/UI overhead
        # is still excluded and is explicitly reported as such.
        combined=[]
        try:
            from src.review_runtime import detect_people
            if not (ROOT/'assets'/'person.onnx').is_file():raise FileNotFoundError('person.onnx')
            detect_people(samples[0]['frames'][0],.4) # warm the real ONNX detector
            print('Measuring selected profile concurrently with real person detector...',flush=True)
            with ThreadPoolExecutor(max_workers=1) as pool:
                for s in samples:
                    start=time.perf_counter()
                    work=pool.submit(detect_people,s['frames'][0],.4)
                    fast.predict_with(processor,model,s['frames'],best)
                    boxes=work.result()
                    combined.append(round(time.perf_counter()-start,4))
                    print('Combined inference',f'{combined[-1]:.3f}s','visible people',len(boxes),flush=True)
            chosen['combined_max_seconds']=max(combined)
            chosen['realtime_target_met']=bool(chosen['realtime_target_met'] and max(combined)<=1.8)
        except Exception as exc:
            chosen['combined_test_warning']=f'{type(exc).__name__}: {exc}'
            print('Concurrent person test unavailable:',exc,flush=True)
        write_json(fast.PROFILE,chosen)
        report['selected']=chosen
        report['status']='APPROVED_SAMPLE_AGREEMENT' if chosen['approved'] else 'EXPERIMENTAL_ONLY'
        write_json(fast.REPORT,report)
        print('\nCPU calibration result',report['status'],flush=True)
        print('Original reference median:',f"{statistics.median(x['seconds'] for x in report['reference']):.2f}s",flush=True)
        print('Selected:',chosen['id'],f"{chosen['max_seconds']:.3f}s worst measured inference",'matches',f"{chosen['matches']}/{chosen['total']}",flush=True)
        if not chosen['approved']:
            print('No profile passed the comparison gate. Original mode remains default; experimental speed mode is available with review-only suggestions.',flush=True)
        elif not chosen['realtime_target_met']:
            print('Optimized mode is faster but not proven to keep pace with 2-second windows.',flush=True)
        else:
            print('Inference speed target passed on these samples. Actual combined pipeline FPS may vary.',flush=True)
        print('Report:',fast.REPORT,flush=True)
        return 0
    except Exception as exc:
        report['status']='ERROR';report['error']=f'{type(exc).__name__}: {exc}'
        write_json(fast.REPORT,report)
        print('Calibration incomplete:',report['error'],flush=True)
        traceback.print_exc()
        return 1

if __name__=='__main__':raise SystemExit(main())
