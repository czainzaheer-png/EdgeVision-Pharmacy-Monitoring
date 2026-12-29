"""Engineering fixtures only. No test labels or boxes are shipped as live predictions."""
import hashlib
import json
import tempfile
import time
import unittest
import urllib.request
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_incident_review import fixture_video
from src.alert_manager import DEFAULT, History
from src.review_engine import ReviewJob
from src import review_runtime as r

def wait_for(assertion, timeout=12):
    until=time.monotonic()+timeout
    while not assertion():
        if time.monotonic()>until: raise AssertionError('Worker timeout')
        time.sleep(.025)

class PriorityTests(unittest.TestCase):
    def test_independent_people_and_priority_scores(self):
        raw=fixture_video(duration=8)
        digest=hashlib.sha256(raw).hexdigest()
        cfg=deepcopy(DEFAULT);cfg.update(snap=False,clip=False)
        with tempfile.TemporaryDirectory() as td, patch.object(r,'_CACHE',Path(td)/'cache'):
            db=History(Path(td)/'test.db')
            def predict(frames,**kwargs):
                time.sleep(.2)
                return np.eye(8)[2],None,.2
            j=r.start_review(raw,cfg,db,'focus',digest,loader=lambda:None,predictor=predict,detector=lambda f,t:[[.1,.1,.3,.8,.9]])
            try:
                wait_for(lambda:j.snapshot()['people_status']=='Complete')
                self.assertTrue(j.snapshot()['people'])
                self.assertEqual(j.snapshot()['people'][0]['count'],1)
                r.request_focus(j,6.,force=True)
                wait_for(lambda:any(x['start']==6 for x in j.snapshot()['rows']))
                row=next(x for x in j.snapshot()['rows'] if x['start']==6)
                self.assertEqual(row['candidate'],'Robbery')
                self.assertEqual(j.snapshot()['alerts'],[])
                url=r.endpoint(j)
                req=urllib.request.Request(url,headers={'Origin':'http://127.0.0.1:8502'})
                with urllib.request.urlopen(req,timeout=3) as res:
                    data=json.load(res)
                    self.assertEqual(res.headers['Access-Control-Allow-Origin'],'http://127.0.0.1:8502')
                    self.assertEqual(data['people'][0]['count'],1)
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(urllib.request.Request(url,headers={'Origin':'https://foreign.example'}),timeout=3)
                self.assertTrue(r.load_cache(j))
            finally:
                j.cancel()
                if j.future:j.future.result(timeout=4)

    def test_exact_saved_recording(self):
        p=Path('Demo Videos/EdgeVision Retail CCTV - recorded sample.mp4')
        if not p.is_file() or not (r.DATA/'index.json').is_file():
            self.assertEqual(r.read_saved('0'*64),([],None))
            self.skipTest('Requires the private exact recording and prediction archive')
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        rows,note=r.read_saved(digest)
        self.assertEqual(len(rows),150)
        self.assertTrue(note)
        self.assertTrue(any(x['candidate']=='Robbery' for x in rows))
        self.assertTrue(all(x['scores'] is None for x in rows))
        self.assertEqual(r.read_saved('0'*64),([],None))

    def test_person_boxes_clipped(self):
        with patch.object(r.vision,'detect',return_value=[(-5,0,20,30,.9),(95,70,20,20,.8)]):
            self.assertEqual(r.detect_people(np.zeros((80,100,3)),.4),[[0.,0.,.15,.375,.9],[.95,.875,1.,1.,.8]])

    def test_stop(self):
        j=ReviewJob('test',deepcopy(DEFAULT),mode='focus')
        j.change(status='Ready')
        j.cancel()
        self.assertEqual(j.snapshot()['status'],'Stopped')
        self.assertFalse(r.request_focus(j,1.))
