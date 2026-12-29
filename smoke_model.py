"""Run genuine local VideoMAE inference on selected CCTV recordings and log results."""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import json
import sys

from src import activity_model as ai
from src.review_engine import segments, sample16, video_info
from src.pipeline import frozen_clip

ROOT = Path(__file__).resolve().parent


def choose_clips():
    clips=sorted((ROOT/'Demo Videos').glob('*.mp4'))+sorted((ROOT/'Blind Test').glob('*/*.mp4'))
    clips=[p for p in clips if not p.name.startswith('00')]
    picked=[]
    for name in ('Fighting', 'Robbery'):
        matches=[p for p in clips if name.lower() in str(p.relative_to(ROOT)).lower()]
        if matches:
            picked.append(matches[0])
    return picked or clips[:2]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('videos', type=Path, nargs='*')
    parser.add_argument('--max-clips', type=int, default=None)
    args=parser.parse_args()
    paths=args.videos or choose_clips()
    if args.max_clips is not None:
        paths = paths[:max(1,args.max_clips)]
    if not paths:
        print('No CCTV clips found. Supply an MP4 path to this script.',flush=True)
        return 1
    report={'started':datetime.now().isoformat(timespec='seconds'),'model':ai.model_name(),
            'notes':'Real forward passes; recording names are not ground truth for sampled windows.',
            'results':[]}
    dest=ROOT/'reports'/'EdgeVision_model_smoke.json'
    dest.parent.mkdir(exist_ok=True,parents=True)
    def save():
        dest.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Verifying and loading actual weights. The first CPU load can take time.',flush=True)
    try:
        _,_,count=ai.load()
        ai.verify_head()
        print(f'Loaded {count:,} parameters and verified tuned classifier.',flush=True)
        for p in paths:
            print(f'\nReading {p.name}',flush=True)
            raw=p.read_bytes()
            duration=video_info(raw)['duration'] or 0
            target=max(0,duration/2-1)
            chosen=None
            for seg in segments(raw):
                if len(seg.frames)<2 or frozen_clip(seg.frames):
                    continue
                chosen=seg
                if seg.end>=target:
                    break
            if chosen is None:
                raise ValueError(f'No moving footage in {p.name}')
            print(f'Running real CPU inference for {chosen.start:.2f}–{chosen.end:.2f}s. Please wait.',flush=True)
            scores,_,elapsed=ai.predict_window(sample16(chosen.frames))
            idx=int(scores.argmax())
            item=dict(file=p.name,start=chosen.start,end=chosen.end,prediction=ai.LABELS[idx],
                      score=float(scores[idx]),inference_seconds=elapsed,
                      scores=dict(zip(ai.LABELS,map(float,scores))))
            report['results'].append(item)
            save()
            print(json.dumps(item,indent=2),flush=True)
        report['status']='PASS: weights verified and real inference returned valid eight-class scores'
        save()
        print('\n'+report['status'],flush=True)
        print('Saved test log:',dest,flush=True)
        return 0
    except Exception as exc:
        report['status']='FAIL: '+type(exc).__name__+': '+str(exc)
        save()
        print(report['status'],flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
