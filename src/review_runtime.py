"""Independent people scan, on-demand video inference and loopback state transport."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlparse
from weakref import WeakValueDictionary
import csv
import json
import math
import secrets
import time

import av
import cv2
import numpy as np

from . import activity_model as activity
from . import fast_activity as fast
from . import vision
from .alert_manager import evidence
from .pipeline import frozen_clip
from .review_engine import ReviewJob, ReviewAlerts, WORKER, analyze, result_row, sample16, segments, video_info

PERSON_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix='people-review')
DATA = Path(__file__).resolve().parents[1] / 'assets' / 'incident_demo'
_REGISTRY = WeakValueDictionary()
_REGISTRY_LOCK = Lock()
_SERVER = None
_CACHE = Path(__file__).resolve().parents[1]/'runtime'/'incident_cache'


def console(job, message):
    line = f'[EdgeVision {job.digest[:8]}] {message}'
    print(line, flush=True)


def add_people(job, item):
    with job.lock:
        existing={r['time']:r for r in job.people}
        existing[item['time']]=item
        job.people=sorted(existing.values(),key=lambda r:r['time'])
        job.people_through=max(job.people_through,item['time'])


def person_samples(raw, stop, interval=2., target=None):
    """Decode only the selected person samples. No activity-model dependency."""
    with av.open(BytesIO(raw), options={'protocol_whitelist':'pipe'}) as media:
        if not media.streams.video:
            raise ValueError('Missing video track')
        stream=media.streams.video[0]
        stream.thread_count=1
        origin=media.start_time/av.time_base if media.start_time is not None else None
        if target is not None and origin is not None:
            try:
                media.seek(int((origin+max(0.,target)) / float(stream.time_base)),
                           stream=stream,backward=True,any_frame=False)
            except (ValueError, OSError, av.error.FFmpegError):
                pass
        next_t=max(0.,target or 0.)
        for frame in media.decode(stream):
            if stop.is_set(): return
            if frame.time is None: continue
            if origin is None: origin=frame.time
            t=max(0.,float(frame.time-origin))
            if not math.isfinite(t): continue
            if t+1e-5<next_t: continue
            if target is not None and t>target+2.: return
            ratio=min(1.,720/max(frame.width,frame.height))
            img=frame.reformat(width=max(1,round(frame.width*ratio)),
                               height=max(1,round(frame.height*ratio)),format='bgr24').to_ndarray()
            yield round(t,4),img
            if target is not None: return
            next_t=(math.floor((t+1e-5)/interval)+1)*interval


def detect_people(frame, threshold):
    boxes=vision.detect(frame,threshold)
    h,w=frame.shape[:2]
    result=[]
    for x,y,a,b,score in boxes:
        l,t,r,b=[max(0.,min(1.,v)) for v in (x/w,y/h,(x+a)/w,(y+b)/h)]
        if r>l and b>t:
            result.append([l,t,r,b,float(score)])
    return result


def scan_people(job, raw, detector=None):
    detector=detector or detect_people
    job.change(people_status='Scanning',people_detail='Person detector is loading')
    console(job,'People scan started (independent of VideoMAE)')
    try:
        for t,frame in person_samples(raw,job.stop):
            if job.stop.is_set(): break
            with job.lock:
                focus=job.person_focus
                job.person_focus=None
                already=any(abs(item['time']-t)<.15 for item in job.people)
            if focus is not None and abs(focus-t)>2.:
                for ft,fi in person_samples(raw,job.stop,target=focus):
                    boxes=detector(fi,job.cfg['score'])
                    add_people(job,dict(time=ft,count=len(boxes),boxes=boxes))
            if not already:
                boxes=detector(frame,job.cfg['score'])
                add_people(job,dict(time=t,count=len(boxes),boxes=boxes))
            job.change(people_detail='Two-second YOLO samples · visible people only')
        job.change(people_status='Stopped' if job.stop.is_set() else 'Complete',
                   people_detail='People scan finished')
        console(job,'People scan '+job.people_status)
    except Exception as exc:
        job.change(people_status='Unavailable',people_detail=f'{type(exc).__name__}: {exc}')
        console(job,'Person detector unavailable: '+str(exc))


def read_saved(digest):
    """Use only genuine historical predictions for an exact identified source."""
    try:
        index=json.loads((DATA/'index.json').read_text(encoding='utf-8'))
        meta=index.get(digest)
        if not meta: return [],None
        path=DATA/meta['csv']
        with path.open(newline='',encoding='utf-8') as f:
            rows=[]
            prev=-1.
            for r in csv.DictReader(f):
                start,end=float(r['start_seconds']),float(r['end_seconds'])
                score=float(r['peak_score_0_to_1'])
                name=r['label']
                if not (0<=start<end and start>=prev and name in activity.LABELS and 0<=score<=1):
                    return [],None
                prev=end
                rows.append(dict(start=start,end=end,label=name,candidate=name,score=score,
                                 scores=None,seconds=None,gate=None,
                                 reason='Saved model result · previous full-recording scene filter',
                                 origin='saved'))
            return rows,meta['description']
    except (OSError, ValueError, KeyError, TypeError):
        return [],None


def cache_file(job):
    key=fast.profile_key(job.cpu_profile) if job.cpu_profile else ''
    return _CACHE/(job.digest+('-'+key if key else '')+'.json')


def cache_signature(job):
    sig={'model':activity.HASHES['model.safetensors'],'head':activity.HEAD_HASH,
            'window':job.cfg['seconds'],'mode':'focus'}
    if job.cpu_profile:sig['cpu_profile']=fast.profile_key(job.cpu_profile)
    return sig


def load_cache(job):
    try:
        data=json.loads(cache_file(job).read_text(encoding='utf-8'))
        if data.get('signature')!=cache_signature(job): return []
        rows=[]
        for r in data['rows']:
            item=result_row(type('Interval',(),{'start':float(r['start']),'end':float(r['end'])})(),
                            r['scores'],r.get('seconds'),limits=job.cfg['limits'])
            item['origin']='local-cache'
            if job.cpu_profile:
                item['backend']=fast.profile_key(job.cpu_profile)
                item['reason']+=' · CPU approximate inference'
                if not job.cpu_profile.get('approved'):item['reason']+=' · Experimental profile: review-only'
            rows.append(item)
        return rows
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save_cache(job):
    try:
        _CACHE.mkdir(parents=True,exist_ok=True)
        with job.lock:
            rows=[r for r in job.rows if r.get('origin') in ('live','local-cache') and r.get('scores') is not None]
        path=cache_file(job)
        tmp=path.with_suffix('.'+job.token+'.tmp')
        tmp.write_text(json.dumps({'signature':cache_signature(job),'rows':rows},allow_nan=False),encoding='utf-8')
        tmp.replace(path)
    except (OSError,ValueError):
        pass


def update_result(job, row, db, batch=None):
    row=dict(row,origin='live')
    if job.cpu_profile:
        row['backend']=fast.profile_key(job.cpu_profile)
        row['reason'] += ' · CPU approximate inference'
    if job.cpu_profile and not job.cpu_profile.get('approved'):
        row['reason'] += ' · Experimental profile: review-only'
        job.add(row)
        save_cache(job)
        return
    job.add(row)
    # Recompute contiguous alerts in time order. Sparse windows never imply a confirmed incident.
    actual=[r for r in job.snapshot()['rows'] if r.get('origin') in ('live','local-cache')]
    rules=ReviewAlerts(job.cfg)
    alerts=[]
    new_alerts=[]
    for r in actual:
        alert=rules.update(r)
        if alert is None: continue
        key=(alert['start'],alert['label'])
        alerts.append(dict(alert,origin='local'))
        if key not in job.logged_alerts:
            job.logged_alerts.add(key)
            new_alerts.append(alert)
    for alert in new_alerts:
        paths=''
        if batch and (job.cfg['snap'] or job.cfg['clip']):
            try: paths=evidence(job.cfg,batch)
            except (OSError,cv2.error): pass
        db.add('Review '+job.digest[:12],alert['start'],alert['label'],alert['score'],paths)
    with job.lock:
        job.alerts=[a for a in job.alerts if a.get('origin')=='saved']+alerts
        job.alerts.sort(key=lambda a:a['start'])
    save_cache(job)


def _focused_worker(job, raw, db, loader=None, predictor=None):
    loader=loader or activity.load
    predictor=predictor or activity.predict_window
    failed=False
    try:
        if job.stop.is_set(): return
        job.change(status='Checking',model_status='Checking local model',detail='Loading the verified CPU model')
        console(job,'Loading actual VideoMAE model')
        if not job.cfg['activity']:
            raise ValueError('Activity model disabled in Settings')
        loader()
        job.change(model_status=activity.model_name()+' · verified')
        while not job.stop.is_set():
            with job.lock:
                target=job.pending_focus
                job.pending_focus=None
                if target is None:
                    job.status='Ready'
                    job.detail='Select any moment for model inference.'
                    return
            job.change(status='Analyzing',active_focus=target,
                       detail=f'Analyzing {target:.2f}s · CPU inference may take over 90 seconds')
            console(job,f'Activity inference requested at {target:.2f}s')
            chosen=None
            for seg in segments(raw,job.cfg['seconds'],job.stop.is_set):
                if seg.start<=target<seg.end:
                    chosen=seg;break
                if seg.start>target: break
            if job.stop.is_set(): return
            if chosen is None:
                job.change(detail='No frames cover the selected time',active_focus=None);continue
            if len(chosen.frames)<2 or frozen_clip(chosen.frames):
                update_result(job,result_row(chosen,reason='Static or insufficient footage'),db)
                job.change(active_focus=None)
                continue
            batch=sample16(chosen.frames)
            scores,_,elapsed=predictor(batch,embedding=False)
            if job.stop.is_set(): return
            row=result_row(chosen,scores,elapsed,limits=job.cfg['limits'])
            update_result(job,row,db,batch)
            console(job,f"Result {chosen.start:.2f}–{chosen.end:.2f}s: {row['candidate']} {row['score']:.1%}; {elapsed:.1f}s CPU")
            job.change(elapsed=elapsed,active_focus=None)
    except Exception as exc:
        failed=True
        job.change(status='Unavailable',model_status='Activity inference unavailable',
                   detail=f'{type(exc).__name__}: {exc}')
        console(job,'Activity worker error: '+str(exc))
    finally:
        with job.lock:
            job.focus_running=False
            job.active_focus=None
            if not failed and not job.stop.is_set() and job.pending_focus is not None:
                job.focus_running=True
                job.future=WORKER.submit(_focused_worker,job,raw,db,loader,predictor)
            if failed:
                job.pending_focus=None
            if job.stop.is_set():
                job.status='Stopped';job.detail='Analysis stopped. Results retained.'


def automatic_worker(job, raw, db, loader=None, predictor=None):
    """Analyze every recording window automatically, in video order; cache real scores."""
    p=job.cpu_profile
    if p and loader is None and predictor is None:
        loader=lambda:fast.load_runtime(p)
        predictor=lambda frames,**kw:fast.predict_runtime(p,frames,**kw)
    else:
        loader=loader or activity.load
        predictor=predictor or activity.predict_window
    try:
        if job.stop.is_set(): return
        if not job.cfg['activity']:
            raise ValueError('Activity model disabled in Settings')
        job.change(status='Analyzing',model_status='Checking cached windows',
                   detail='Automatically analyzing the full recording')
        console(job,'Automatic recording analysis started')
        loaded=False
        for seg in segments(raw,job.cfg['seconds'],job.stop.is_set):
            if job.stop.is_set():return
            with job.lock:
                cached=next((r for r in job.rows
                             if r['start']==seg.start and r.get('origin')=='local-cache'
                             and abs(r['end']-seg.end)<.05),None)
            job.change(active_focus=seg.start,detail=f'Analyzing {seg.start:.2f}–{seg.end:.2f}s automatically')
            if cached:
                job.change(scan_through=seg.end,active_focus=None)
                continue
            if len(seg.frames)<2 or frozen_clip(seg.frames):
                update_result(job,result_row(seg,reason='Static or insufficient footage'),db)
            else:
                if not loaded:
                    job.change(status='Checking',model_status='Checking local model',
                               detail='Automatically loading the verified local model')
                    loader()
                    loaded=True
                    job.change(status='Analyzing',model_status=fast.label(p) if p else activity.model_name()+' · verified')
                if job.stop.is_set():return
                batch=sample16(seg.frames)
                scores,_,elapsed=predictor(batch,embedding=False)
                if job.stop.is_set():return
                row=result_row(seg,scores,elapsed,limits=job.cfg['limits'])
                update_result(job,row,db,batch)
                console(job,f"Automatic result {seg.start:.2f}–{seg.end:.2f}s: {row['candidate']} {row['score']:.1%}; {elapsed:.1f}s CPU")
                job.change(elapsed=elapsed)
            job.change(scan_through=seg.end,active_focus=None)
        if not job.stop.is_set():
            job.change(status='Complete',model_status=(job.model_status if loaded else 'Saved local inference / static footage'),detail='Automatic recording analysis complete. Play or replay with synchronized results.')
    except Exception as exc:
        job.change(status='Unavailable',model_status='Activity inference unavailable',
                   detail=f'{type(exc).__name__}: {exc}')
        console(job,'Automatic worker error: '+str(exc))
    finally:
        job.change(active_focus=None)
        if job.stop.is_set():
            job.change(status='Stopped',detail='Analysis stopped. Completed results retained.')
        console(job,'Automatic activity analysis '+job.status)


def request_focus(job, target, force=False, person_only=False):
    if not math.isfinite(target): return False
    with job.lock:
        if job.stop.is_set(): return False
        duration=job.duration
        if duration is not None:
            target=max(0.,min(target,max(0.,duration-.001)))
        else: target=max(0.,target)
        sample=math.floor(target/2)*2.
        job.person_focus=sample
        if person_only:
            return True
        if job.mode!='focus':
            return False
        t=math.floor(target/job.cfg['seconds'])*job.cfg['seconds']
        if not force and any(r['start']<=target<r['end'] for r in job.rows):
            return True
        if job.active_focus==t or job.pending_focus==t:
            return True
        job.pending_focus=t
        if job.focus_running:
            return True
        job.focus_running=True
        job.status='Queued'
        job.detail=f'Priority window requested at {t:.2f}s'
        job.future=WORKER.submit(_focused_worker,job,job.raw,job.db,
                                 job.test_loader,job.test_predictor)
    return True


def start_review(raw,cfg,db,mode,digest,*,loader=None,predictor=None,detector=None,cpu_profile=None):
    job=ReviewJob(digest,cfg,mode)
    if cpu_profile and mode in ('auto','synchronized'):
        job.cpu_profile=cpu_profile
        # Buffer a few source seconds once before normal-speed playback.
        # The browser never pauses playback to wait for later classifications.
        if cpu_profile.get('realtime_target_met'):job.buffer_seconds=4.
    job.raw=raw;job.db=db;job.token=secrets.token_urlsafe(24)
    job.test_loader=loader;job.test_predictor=predictor
    try:
        info=video_info(raw)
        job.duration=info['duration']
    except Exception as exc:
        job.status='Unavailable';job.detail=str(exc);job.token='';return job
    if mode in ('focus','auto','synchronized'):
        saved,note=read_saved(digest)
        for r in saved:
            if r['score']<cfg['limits'][r['candidate']]:
                r.update(label='Uncertain',reason='Saved candidate below current threshold')
        local=load_cache(job)
        with job.lock:
            rows={r['start']:r for r in saved}
            rows.update({r['start']:r for r in local})
            job.rows=sorted(rows.values(),key=lambda r:r['start'])
            job.through=max((r['end'] for r in job.rows),default=0.)
            job.saved_note=note
            job.model_status='Previous actual results available' if saved or local else 'Ready for local inference'
            job.status='Ready'
            job.detail=('Previous actual predictions loaded by exact video checksum.' if saved
                        else 'Automatic model analysis is ready.' if mode!='focus' else 'Select a moment to obtain a local activity prediction.')
        rules=ReviewAlerts(cfg)
        for r in saved:
            a=rules.update(r)
            if a: job.alerts.append(dict(a,origin='saved'))
        if local and (not job.cpu_profile or job.cpu_profile.get('approved')):
            rules=ReviewAlerts(cfg)
            for r in sorted(local,key=lambda r:r['start']):
                a=rules.update(r)
                if a:
                    job.alerts.append(dict(a,origin='local'))
                    job.logged_alerts.add((a['start'],a['label']))
        if mode in ('auto','synchronized'):
            job.change(status='Queued',detail='Automatic full-recording scan queued. No manual selection required.')
            job.future=WORKER.submit(automatic_worker,job,raw,db,loader,predictor)
    else:
        job.change(status='Queued',detail='Full scan queued. On this CPU each 2s clip may take over 90s.')
        def full():
            job.change(status='Checking',detail='Opening video and verifying model')
            console(job,'Full recording scan started')
            analyze(job,raw,db,predictor=predictor,loader=loader)
            console(job,'Full recording scan '+job.status)
        job.future=WORKER.submit(full)
    job.people_future=PERSON_POOL.submit(scan_people,job,raw,detector)
    if mode=='focus' and not job.rows:
        request_focus(job,0.)
    with _REGISTRY_LOCK:
        _REGISTRY[job.token]=job
    return job


def _allowed(origin):
    if not origin: return False
    try:
        u=urlparse(origin)
        return u.scheme in ('http','https') and u.hostname in ('127.0.0.1','localhost','::1') and not u.username
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,code,body=None):
        origin=self.headers.get('Origin','')
        data=json.dumps(body if body is not None else {},allow_nan=False).encode()
        self.send_response(code)
        if _allowed(origin):
            self.send_header('Access-Control-Allow-Origin',origin)
            self.send_header('Vary','Origin')
            self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers','Content-Type')
            self.send_header('Access-Control-Allow-Private-Network','true')
        self.send_header('Content-Type','application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError): pass
    def allowed_job(self):
        if not _allowed(self.headers.get('Origin','')):
            self.reply(403,{'error':'Local browser origin required'});return None
        token=urlparse(self.path).path.strip('/')
        with _REGISTRY_LOCK:
            job=_REGISTRY.get(token)
        if job is None:self.reply(404,{'error':'Recording session expired'})
        return job
    def do_OPTIONS(self):
        if not _allowed(self.headers.get('Origin','')):self.reply(403);return
        self.reply(200)
    def do_GET(self):
        job=self.allowed_job()
        if job:self.reply(200,job.snapshot())
    def do_POST(self):
        job=self.allowed_job()
        if not job:return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=512:raise ValueError('Invalid length')
            data=json.loads(self.rfile.read(length))
            t=float(data['time'])
            if not math.isfinite(t) or t<0:raise ValueError('Invalid time')
            ok=request_focus(job,t,bool(data.get('force')),bool(data.get('person_only')))
            self.reply(200,{'accepted':ok})
        except (ValueError,TypeError,KeyError,json.JSONDecodeError):
            self.reply(400,{'error':'Invalid time request'})


def endpoint(job):
    global _SERVER
    if not job.token:return None
    with _REGISTRY_LOCK:
        if _SERVER is None:
            _SERVER=ThreadingHTTPServer(('127.0.0.1',0),Handler)
            _SERVER.daemon_threads=True
            Thread(target=_SERVER.serve_forever,daemon=True,name='edgevision-state').start()
        return f'http://127.0.0.1:{_SERVER.server_port}/{job.token}'
