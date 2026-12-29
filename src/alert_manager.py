from collections import deque
import sqlite3, csv, io, shutil, uuid
from pathlib import Path
from datetime import datetime
import cv2, numpy as np
from .activity_model import LABELS

DEFAULT=dict(line=.5,room=.75,score=.4,queue=5,crowd=10,seconds=2.,stride=8,
             confirm=2,cooldown=30,snap=False,clip=False,activity=True,
             limits={s:.70 for s in LABELS})

class Alerts:
    def __init__(self,settings):
        self.cfg=settings
        self.last={}
        self.recent=deque(maxlen=3)
        self.label=None
        self.streak=0

    def reset_predictions(self):
        """Break consecutive confirmation without resetting alert cooldowns."""
        self.recent.clear()
        self.streak=0
        self.label=None

    def allowed(self,label,t):
        if t-self.last.get(label,-1e9)<self.cfg['cooldown']: return False
        self.last[label]=t
        return True

    def classify(self,scores):
        scores=np.asarray(scores,dtype=float)
        if (scores.shape!=(len(LABELS),) or not np.isfinite(scores).all()
                or scores.min()<0 or scores.max()>1 or not np.isclose(scores.sum(),1,atol=1e-4)):
            self.reset_predictions()
            raise ValueError('Invalid activity probabilities')
        self.recent.append(scores)
        avg=np.mean(self.recent,axis=0)
        top=[(LABELS[i],float(avg[i])) for i in avg.argsort()[::-1][:3]]
        name,score=top[0]
        if score<self.cfg['limits'][name] or scores[LABELS.index(name)]<self.cfg['limits'][name] or scores.argmax()!=avg.argmax():
            name='Uncertain'
        self.streak=self.streak+1 if self.label==name else 1
        self.label=name
        return name,top,name not in ('Normal','Uncertain') and self.streak>=self.cfg['confirm']

class History:
    def __init__(self,path='runtime/history.sqlite'):
        self.path=Path(path)
        self.path.parent.mkdir(exist_ok=True,parents=True)
        self.sql("""CREATE TABLE IF NOT EXISTS incidents(
        id INTEGER PRIMARY KEY, logged TEXT, source TEXT, seconds REAL, activity TEXT,
        priority TEXT, confidence REAL, review TEXT DEFAULT 'Pending', evidence TEXT)""")

    def sql(self,q,params=()):
        con=sqlite3.connect(self.path)
        con.row_factory=sqlite3.Row
        try:
            with con: return [dict(r) for r in con.execute(q,params)]
        finally: con.close()

    def add(self,source,t,name,score=None,evidence=''):
        level='High' if name in LABELS[1:4] else 'Medium' if name in LABELS else 'Operational'
        now=datetime.now().isoformat(timespec='seconds')
        self.sql('INSERT INTO incidents(logged,source,seconds,activity,priority,confidence,evidence) VALUES(?,?,?,?,?,?,?)',
                 (now,source,round(t,2),name,level,score,evidence))
        return level,now

    def rows(self):
        return self.sql('SELECT * FROM incidents ORDER BY id DESC')

    def review(self,key,value):
        self.sql('UPDATE incidents SET review=? WHERE id=?',(value,key))

def export(rows):
    buf=io.StringIO()
    if rows:
        writer=csv.DictWriter(buf,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return buf.getvalue()

def evidence(cfg,frames,folder=Path('runtime')):
    if not (cfg['snap'] or cfg['clip']): return ''
    if shutil.disk_usage(folder).free<250_000_000: raise OSError('Low disk space')
    stem=datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    if not len(frames):
        raise OSError('No frames available')
    paths=[]
    try:
        if cfg['snap']:
            path=folder/(stem+'.jpg')
            paths.append(path)
            if not cv2.imwrite(str(path),frames[-1]):
                raise OSError('Snapshot failed')
        if cfg['clip'] and len(frames)>1:
            path=folder/(stem+'.avi')
            paths.append(path)
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),
                                   15/cfg['seconds'],frames[-1].shape[1::-1])
            try:
                if not writer.isOpened():
                    raise OSError('Clip failed')
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()
            # VideoWriter can silently drop frames, even after a successful open.
            video=cv2.VideoCapture(str(path))
            try:
                for _ in frames:
                    if not video.read()[0]:
                        raise OSError('Incomplete clip')
            finally:
                video.release()
        return ', '.join(path.name for path in paths)
    except Exception:
        for path in paths:
            path.unlink(missing_ok=True)
        raise
