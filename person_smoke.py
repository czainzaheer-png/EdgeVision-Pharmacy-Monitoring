"""Test real person detections on available local footage and save the measured output."""
import json
from pathlib import Path
from time import perf_counter
from threading import Event
from src.review_runtime import person_samples, detect_people

ROOT=Path(__file__).resolve().parent

def main():
    assets=ROOT/'assets'/'person.onnx'
    if not assets.is_file():
        print('WARNING: assets/person.onnx missing. People detection unavailable.')
        return 1
    p=ROOT/'Demo Videos'/'EdgeVision Retail CCTV - recorded sample.mp4'
    if not p.is_file():
        clips=list((ROOT/'Demo Videos').glob('*.mp4'))
        if not clips:
            print('WARNING: No local source video for real person test.')
            return 1
        p=clips[0]
    data=p.read_bytes()
    report={'video':p.name,'model':str(assets.relative_to(ROOT)),'samples':[]}
    try:
        for t in (0.,2.,4.):
            for ft,frame in person_samples(data,Event(),target=t):
                start=perf_counter()
                boxes=detect_people(frame,.4)
                item=dict(time=ft,people=len(boxes),seconds=round(perf_counter()-start,3))
                report['samples'].append(item)
                print(f"Real YOLO: {ft:.2f}s · {item['people']} people · {item['seconds']}s",flush=True)
        if not report['samples']:raise ValueError('No video samples decoded')
        report['status']='PASS'
    except Exception as exc:
        report['status']='ERROR';report['error']=f'{type(exc).__name__}: {exc}'
        print(report['error'],flush=True)
    out=ROOT/'reports'/'EdgeVision_people_smoke.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Person test:',report['status'],'·',out,flush=True)
    return 0 if report['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(main())
