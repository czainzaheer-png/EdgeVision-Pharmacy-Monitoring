"""Automatic playback mode engineering tests; all model fixtures are synthetic."""
import hashlib
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_incident_review import fixture_video
from src.alert_manager import DEFAULT, History
from src import review_runtime as r

class AutoTests(unittest.TestCase):
    def test_auto_processes_every_window_without_interaction_and_resumes_cache(self):
        raw=fixture_video(duration=9)
        digest=hashlib.sha256(raw).hexdigest()
        cfg=deepcopy(DEFAULT);cfg.update(snap=False,clip=False)
        with tempfile.TemporaryDirectory() as td,patch.object(r,'_CACHE',Path(td)/'cache'):
            db=History(Path(td)/'test.db'); calls=[]
            def predict(frames,**kwargs):
                calls.append(len(frames))
                time.sleep(.05)
                return np.eye(8)[1 if len(calls)==1 else 2],None,.05
            j=r.start_review(raw,cfg,db,'auto',digest,loader=lambda:None,predictor=predict,detector=lambda f,t:[])
            j.future.result(timeout=15);j.people_future.result(timeout=15)
            self.assertEqual(j.status,'Complete')
            self.assertEqual([(x['start'],x['end']) for x in j.rows],[(0,2),(2,4),(4,6),(6,8),(8,9)])
            self.assertEqual(len(calls),5)
            self.assertEqual(j.snapshot()['scan_through'],9)
            self.assertEqual(j.rows[0]['label'],'Fighting')
            self.assertEqual(j.rows[1]['label'],'Robbery')
            self.assertTrue(j.alerts)
            # The same actual scores (here injected fixture scores) are loaded without a second inference.
            j2=r.start_review(raw,cfg,db,'synchronized',digest,loader=lambda:self.fail('cached model reloaded'),predictor=lambda *a,**k:self.fail('cached window reanalyzed'),detector=lambda f,t:[])
            j2.future.result(timeout=10);j2.people_future.result(timeout=10)
            self.assertEqual(j2.status,'Complete')
            self.assertEqual(len(j2.rows),5)
            self.assertEqual(j2.snapshot()['scan_through'],9)
            self.assertTrue(j2.alerts)
    def test_failure_visible_no_predicted_incident(self):
        raw=fixture_video()
        with tempfile.TemporaryDirectory() as td,patch.object(r,'_CACHE',Path(td)/'cache'):
            db=History(Path(td)/'test.db')
            def fail():raise FileNotFoundError('model missing')
            j=r.start_review(raw,deepcopy(DEFAULT),db,'auto',hashlib.sha256(raw).hexdigest(),loader=fail,detector=lambda f,t:[])
            j.future.result(timeout=10);j.people_future.result(timeout=10)
            self.assertEqual(j.status,'Unavailable')
            self.assertEqual(j.rows,[])
            self.assertIn('model missing',j.detail)
