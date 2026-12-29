from pathlib import Path
import cv2, numpy as np, csv, sys
from src import activity_model as ai
from src.alert_manager import Alerts, DEFAULT
from src.pipeline import quality,frozen_clip
clips = [('Fighting033_x264.mp4','Fighting',570,840),('Robbery102_x264.mp4','Robbery',1080,1560),('VID-20261222-WA0008.mp4','Normal',0,None)]
base=Path(sys.argv[1])
def sample(file,a,b):
    cap=cv2.VideoCapture(str(base/file))
    try:
        assert cap.isOpened(),file
        fps=cap.get(5)
        n=int(cap.get(7))
        print(file,n,fps,flush=True)
        mid=(a+(b or n))//2
        start=mid-round(2*fps)
        for i in range(3):
            frames=[]
            for j in np.linspace(start+i*fps,start+(i+2)*fps-1,16).round().astype(int):
                cap.set(1,int(j))
                ok,img=cap.read()
                assert ok
                frames.append(img)
            yield frames
    finally: cap.release()
batches=[list(sample(f,a,b)) for f,l,a,b in clips]
if '--check' in sys.argv: sys.exit()
print(ai.load()[2],flush=True)
with open('reports/incident_validation.csv','w',newline='') as out:
    writer=csv.writer(out)
    writer.writerow(['file','actual','case','predicted','confidence','review','confirmed','seconds','quality']+ai.LABELS)
    for (f,l,a,b),batch in zip(clips,batches):
        cases=list(enumerate(batch))+[('low_light',[cv2.convertScaleAbs(x,alpha=.16) for x in batch[1]]),('blur',[cv2.GaussianBlur(x,(21,21),7) for x in batch[1]]),('freeze',[batch[1][0]]*16)]
        alerts=Alerts(DEFAULT)
        for case,frames in cases:
            scores,t=ai.predict(frames)
            name,top,confirmed=(alerts if isinstance(case,int) else Alerts(DEFAULT)).classify(scores)
            if frozen_clip(frames): name,confirmed='Uncertain',False
            row=[f,l,case,ai.LABELS[scores.argmax()],round(float(scores.max()),4),name,confirmed,round(t,2),quality(cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY))]
            print(row,flush=True)
            writer.writerow(row+scores.tolist())
            out.flush()
