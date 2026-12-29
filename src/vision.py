import cv2
import numpy as np
from math import dist
from functools import lru_cache

@lru_cache
def model():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession("assets/person.onnx", opts, providers=["CPUExecutionProvider"])

def detect(frame, threshold=.4):
    h,w = frame.shape[:2]
    r = 640/max(h,w)
    a,b = round(w*r),round(h*r)
    x,y = (640-a)//2,(640-b)//2
    pad = np.full((640,640,3),114,np.uint8)
    pad[y:y+b,x:x+a] = cv2.resize(frame,(a,b))
    net = model()
    raw = net.run(None,{net.get_inputs()[0].name:cv2.dnn.blobFromImage(pad,1/255,swapRB=True)})[0][0].T
    boxes,scores = [],[]
    for u,v,i,j,p,*rest in raw[(raw[:,4]>threshold)&(raw[:,4:].argmax(1)==0)]:
        boxes.append([int((u-i/2-x)/r),int((v-j/2-y)/r),int(i/r),int(j/r)])
        scores.append(float(p))
    return [(*boxes[k],scores[k]) for k in np.ravel(cv2.dnn.NMSBoxes(boxes,scores,threshold,.45))]

class Monitor:
    def __init__(self,line=.5,room=.75):
        self.line,self.room = line,room
        self.old,self.events,self.serial = {},[],0

    def step(self,points,t):
        pairs = sorted((dist(pt,state[0]),i,k) for i,pt in enumerate(points)
                       for k,state in self.old.items() if t-state[1] <= 1)
        ids,used = {},set()
        for d,i,k in pairs:
            if d<.18 and i not in ids and k not in used:
                ids[i]=k
                used.add(k)
        self.old={k:s for k,s in self.old.items() if t-s[1]<=1}
        self.queue=self.bench=0
        for i,(x,y) in enumerate(points):
            if i not in ids:
                self.serial+=1
                ids[i]=self.serial
            k=ids[i]
            _,_,side,inside=self.old.get(k,(None,None,0,False))
            new=side if abs(y-self.line)<.02 else (1 if y>self.line else -1)
            if side*new<0:
                self.events.append((t,k,"Entry" if new>0 else "Exit"))
            restricted=x>=self.room
            if restricted and not inside:
                self.events.append((t,k,"Room entry" if k in self.old else "Room presence"))
            self.old[k]=((x,y),t,new,restricted)
            self.queue+=.35<=x<self.room
            self.bench+=x<.35
        return [ids[i] for i in range(len(points))]

def process(frame,m,t,threshold=.4):
    h,w=frame.shape[:2]
    boxes=detect(frame,threshold)
    pts=[((x+a/2)/w,min(1,(y+b)/h)) for x,y,a,b,p in boxes]
    ids=m.step(pts,t)
    for f,label,color in [(0,'BENCH',(220,140,60)),(.35,'QUEUE',(145,185,0)),(m.room,'ROOM',(70,60,240))]:
        u=int(w*f)
        cv2.line(frame,(u,0),(u,h),color,3)
        cv2.putText(frame,label,(u+4,28),0,.65,color,2)
    cv2.line(frame,(0,int(h*m.line)),(w,int(h*m.line)),(20,210,255),3)
    for k,(x,y,a,b,p),pt in zip(ids,boxes,pts):
        c=(65,70,255) if pt[0]>=m.room else (110,255,105)
        cv2.rectangle(frame,(x,y),(x+a,y+b),c,3)
        cv2.putText(frame,f'#{k} {p:.0%}',(max(x,0),max(48,y-6)),0,.75,c,2)
    return ids

def storage(rate=2,days=30,clips=300):
    """Decimal GB. Clips count across the site, one stream each."""
    return 3*rate*12*3600*days/8000, clips*10*rate*days/8000
