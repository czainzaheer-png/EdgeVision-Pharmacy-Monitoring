import os
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL','-8')
import cv2, numpy as np
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Thread, Event
from queue import Queue, Empty, Full
from time import monotonic
from .vision import Monitor, process
from . import activity_model as ai
from .alert_manager import Alerts, History, evidence

def quality(gray):
    if gray.mean()<35: return 'Low light'
    if gray.std()<6: return 'Possible obstruction'
    if cv2.Laplacian(gray,cv2.CV_64F).var()<25: return 'Blur or low detail'
    return ''

def frozen_clip(frames):
    if len(frames)<2: return True
    reference=cv2.resize(frames[0],(96,54),interpolation=cv2.INTER_AREA)
    return all(np.array_equal(reference,cv2.resize(f,(96,54),interpolation=cv2.INTER_AREA))
               for f in frames[1:])

def window(samples):
    return [samples[i] for i in np.linspace(0,len(samples)-1,16).round().astype(int)]

def decode(data):
    import av,io
    with av.open(io.BytesIO(data),format=None,options={'protocol_whitelist':'pipe'}) as container:
        if not container.streams.video: raise ValueError('Missing video track')
        stream=container.streams.video[0]
        fps=float(stream.average_rate or 25)
        n=0
        for n,frame in enumerate(container.decode(stream),1):
            if frame.width*frame.height>33000000: raise ValueError('Frame too large')
            yield (n-1)/fps,frame.to_ndarray(format='bgr24'),fps
        if not n or n+1<stream.frames: raise ValueError('Incomplete file')

class Run:
    def __init__(self,kind,source,cfg,db=None):
        self.kind,self.source,self.cfg=kind,source,cfg
        self.live=kind in ('Webcam','USB','RTSP')
        self.stop=Event()
        self.done=Event()
        self.buffer=Queue(2)
        self.history=db or History()
        self.alerts=Alerts(cfg)
        self.monitor=Monitor(cfg['line'],cfg['room'])
        self.rows=deque(maxlen=7200)
        self.results=deque(maxlen=2000)
        self.notices=deque(maxlen=10)
        self.health=deque(maxlen=500)
        self.counts=Counter()
        self.status='Opening'
        self.warning=self.issue=''
        self.model='Waiting' if cfg['activity'] else 'Disabled'
        self.frame=None
        self.prediction=None
        self.ready_status=None
        self.dropped=self.decoded=self.processed=self.fps=self.latency=0
        self.nominal=None
        self.heartbeat=monotonic()
        self.thread=Thread(target=self.run,daemon=True)

    def start(self):
        self.thread.start()
        return self

    def capture(self):
        origin=monotonic()
        try:
            for attempt in range(4):
                if self.stop.is_set(): return
                self.status='Connecting' if not attempt else 'Reconnecting '+str(attempt)
                cam=None
                try:
                    cam=(cv2.VideoCapture(self.source,cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,5000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,4000])
                        if self.kind=='RTSP' else cv2.VideoCapture(self.source))
                    cam.set(cv2.CAP_PROP_BUFFERSIZE,1)
                    while cam.isOpened() and not self.stop.is_set() and monotonic()-self.heartbeat<90:
                        ok,image=cam.read()
                        if not ok: break
                        t=monotonic()-origin
                        self.status='Connected'
                        if self.buffer.full():
                            try:
                                self.buffer.get_nowait()
                                self.dropped+=1
                            except Empty: pass
                        self.buffer.put_nowait((t,image,None))
                except (cv2.error,Full): pass
                finally:
                    if cam is not None: cam.release()
                self.status='Disconnected'
                self.health.append((round(monotonic()-origin,2),0))
                if self.stop.is_set() or monotonic()-self.heartbeat>=90: return
                if attempt<3: self.stop.wait(2)
        finally: self.done.set()

    def frames(self):
        if self.live:
            while not self.stop.is_set() and (not self.done.is_set() or not self.buffer.empty()):
                try: yield self.buffer.get(timeout=.3)
                except Empty: continue
        elif self.kind.endswith('image'):
            pic=cv2.imdecode(np.frombuffer(self.source,np.uint8),cv2.IMREAD_COLOR)
            if pic is None: raise ValueError('Invalid image')
            yield 0.,pic,None
        else: yield from decode(self.source)

    def notify(self,name,t,frames,score=None):
        if not self.alerts.allowed(name,t): return
        paths=''
        try: paths=evidence(self.cfg,frames)
        except Exception: self.issue='Evidence unavailable. Check disk space and codecs.'
        level,stamp=self.history.add(self.kind,t,name,score,paths)
        self.counts[level]+=1
        self.notices.appendleft((level,f'{stamp} · {name} · {t:.2f}s · Review required'))

    def finish_prediction(self,job):
        future,t,frames=job
        if self.stop.is_set(): return
        try:
            scores,elapsed=future.result()
            if self.stop.is_set(): return
            name,top,confirmed=self.alerts.classify(scores)
        except Exception as e:
            self.alerts.reset_predictions()
            self.prediction=None
            self.model='Unavailable · '+type(e).__name__
            return
        if self.ready_status:
            self.model=self.ready_status
        if frozen_clip(frames):
            name,confirmed='Uncertain',False
            self.alerts.reset_predictions()
        self.prediction=(t,name,top,elapsed)
        self.results.append(dict(seconds=t,activity=name,confidence=top[0][1],latency=elapsed))
        if confirmed: self.notify(name,t,frames,top[0][1])

    def run(self):
        reader=Thread(target=self.capture,daemon=True) if self.live else None
        if reader: reader.start()
        else: self.status='Decoding'
        pool=ThreadPoolExecutor(1)
        try:
            cfg=self.cfg
            activity=cfg['activity'] and not self.kind.endswith('image')
            loader=pool.submit(ai.load) if activity else None
            self.model='Loading' if activity else 'Off for this run'
            samples=deque(maxlen=16)
            next_sample=next_detect=0.
            previous=None
            last_change=0.
            job=None
            since=0
            base=monotonic()
            events=0
            for t,frame,self.nominal in self.frames():
                if self.stop.is_set(): break
                self.decoded+=1
                if job and job[0].done():
                    self.finish_prediction(job)
                    job=None
                if loader and (loader.done() or not self.live):
                    try:
                        self.model=f'Ready · {ai.model_name()} · {loader.result()[2]:,} parameters'
                        self.ready_status=self.model
                    except Exception as e:
                        activity=False
                        self.model='Missing weights' if isinstance(e,FileNotFoundError) else 'Load failed · '+type(e).__name__
                    loader=None
                if t+1e-6<min(next_sample,next_detect): continue
                if max(frame.shape[:2])>960:
                    r=960/max(frame.shape[:2])
                    frame=cv2.resize(frame,None,fx=r,fy=r,interpolation=cv2.INTER_AREA)
                if t+1e-6>=next_sample:
                    samples.append(frame.copy())
                    next_sample=max(next_sample+cfg['seconds']/15,t+.001)
                    since+=1
                    if activity and not loader and len(samples)==16 and since>=cfg['stride']:
                        if job and not self.live:
                            self.finish_prediction(job)
                            job=None
                        if not job and self.ready_status:
                            batch=list(samples)
                            job=(pool.submit(ai.predict,batch),t,batch)
                            since=0
                if t+1e-6<next_detect: continue
                next_detect=t+.125
                small=cv2.cvtColor(cv2.resize(frame,(240,144)),cv2.COLOR_BGR2GRAY)
                if previous is None or cv2.absdiff(previous,small).mean()>.5: last_change=t
                previous=small
                self.warning='Frozen or static view' if t-last_change>3 else quality(small)
                start=monotonic()
                m=self.monitor
                ids=process(frame,m,t,cfg['score'])
                self.latency=monotonic()-start
                self.processed+=1
                self.fps=self.processed/max(.000001,monotonic()-base)
                self.frame=frame
                if self.live: self.health.append((round(t,2),1))
                for _,_,event in m.events[events:]:
                    self.counts[event]+=1
                    if event.startswith('Room'): self.notify(event,t,list(samples))
                events=len(m.events)
                if m.queue>=cfg['queue']: self.notify('Long queue',t,list(samples))
                if len(ids)>=cfg['crowd']: self.notify('Overcrowding',t,list(samples))
                self.rows.append(dict(seconds=round(t,2),occupancy=len(ids),queue=m.queue,bench=m.bench,
                    restricted=sum(s[3] and s[1]==t for s in m.old.values()),entries=self.counts['Entry'],exits=self.counts['Exit']))
            if not self.stop.is_set() and not self.live and activity and 1<len(samples)<16:
                self.warning='Short clip · repeated samples'
                batch=window(samples)
                job=(pool.submit(ai.predict,batch),t,batch)
            if job: self.finish_prediction(job)
            if not self.live: self.status='Complete'
        except Exception as e:
            self.status='Processing failed · '+type(e).__name__
            self.issue='Check source, codec, detector and free disk space.'
        finally:
            if self.stop.is_set(): self.status='Stopping'
            self.stop.set()
            if reader: reader.join()
            pool.shutdown(wait=True,cancel_futures=True)
            if self.status in ('Stopping','Connected','Disconnected'): self.status='Stopped' if self.status=='Stopping' else 'Disconnected'
            self.source=None
