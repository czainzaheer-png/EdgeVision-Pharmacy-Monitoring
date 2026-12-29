"""Engineering tests. Synthetic test vectors are never used in the production UI."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import av
import numpy as np

from src import activity_model as ai
from src.alert_manager import DEFAULT, History
from src.review_engine import (Segment, ReviewJob, ReviewAlerts, analyze,
                               result_row, sample16, segments, video_info)


def fixture_video(duration=5, fps=12, static=False):
    out = BytesIO()
    with av.open(out, mode='w', format='mp4') as container:
        stream = container.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for i in range(duration*fps):
            data = np.zeros((64, 96, 3), np.uint8)
            x = 5 if static else 5 + i % 45
            data[8:34, x:x+20] = (80, 120, 220)
            frame = av.VideoFrame.from_ndarray(data, format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out.getvalue()


class IncidentReviewTests(TestCase):
    def test_checkpoint_configuration_and_tuned_head(self):
        ai.verify(configs_only=True)
        if not (ai.ROOT/'head.safetensors').is_file():
            self.skipTest('Requires the private tuned head')
        state = ai.verify_head()
        self.assertEqual(state['weight'].shape, (8, 1024))
        self.assertEqual(state['gateW'].shape, (1, 2049))
        self.assertEqual(ai.LABELS[:4], ['Normal','Fighting','Robbery','Assault'])
        with TemporaryDirectory() as d:
            path = Path(d)/'head.safetensors'
            path.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                ai.verify_head(Path(d))

    def test_context_matches_training_formula(self):
        if not (ai.ROOT/'head.safetensors').is_file():
            self.skipTest('Requires the private tuned head')
        import torch
        state = ai.verify_head()
        x = np.random.default_rng(171).normal(size=(8, 1024)).astype('float32')
        v = torch.from_numpy(x)
        delta = v-v.median(0).values
        norm = delta.norm(dim=1)
        med = norm.median().clamp(min=.1)
        z = torch.cat([delta/med*25,delta.abs()/med*15,(norm/med-1)[:,None]*10],1)
        expect = torch.nn.functional.linear(z, torch.from_numpy(state['gateW'].copy()),
                                            torch.from_numpy(state['gateB'].copy())).flatten().sigmoid().numpy()
        actual, cutoff = ai.scene_gate(x, state)
        np.testing.assert_allclose(actual, expect, atol=2e-6)
        self.assertEqual(cutoff, float(state['cut']))

    def test_timestamped_windows_include_last_partial_clip(self):
        raw = fixture_video()
        self.assertAlmostEqual(video_info(raw)['duration'], 5.)
        rows = list(segments(raw))
        self.assertEqual([(x.start,x.end) for x in rows], [(0.,2.),(2.,4.),(4.,5.)])
        self.assertTrue(all(len(sample16(s.frames))==16 for s in rows))
        self.assertLessEqual(max(len(s.frames) for s in rows),16)

    def test_cancel_before_decoding(self):
        self.assertEqual(list(segments(fixture_video(),cancelled=lambda:True)), [])

    def test_low_confidence_and_cooldown(self):
        cfg = deepcopy(DEFAULT)
        rules = ReviewAlerts(cfg)
        uncertain = result_row(Segment(0,2,[]),[0,.51,.49,0,0,0,0,0],limits=cfg['limits'])
        self.assertEqual((uncertain['label'],uncertain['candidate']), ('Uncertain','Fighting'))
        self.assertIsNone(rules.update(uncertain))
        for i in range(3):
            row = result_row(Segment(2*i,2*i+2,[]), np.eye(8)[2], limits=cfg['limits'])
            alert = rules.update(row)
            self.assertEqual(bool(alert), i==1)
            if alert:
                self.assertEqual((alert['start'],alert['end'],alert['label']), (0,4,'Robbery'))

    def test_noncontiguous_windows_never_confirm(self):
        rules = ReviewAlerts(DEFAULT)
        for a in (0,4,8):
            row = result_row(Segment(a,a+2,[]),np.eye(8)[1],limits=DEFAULT['limits'])
            self.assertIsNone(rules.update(row))

    def test_gate_keeps_class_scores_and_marks_suppression(self):
        row = result_row(Segment(0,2,[]), np.eye(8)[2], gate=.2, cutoff=.7, limits=DEFAULT['limits'])
        self.assertEqual(row['label'], 'Uncertain')
        self.assertEqual((row['candidate'],row['score']), ('Robbery',1.))
        self.assertIn('suppressed', row['reason'])

    def test_missing_or_invalid_scores(self):
        for invalid in [[.1]*8, [float('nan')]*8, [0]*7]:
            with self.assertRaises(ValueError):
                result_row(Segment(0,2,[]), invalid, limits=DEFAULT['limits'])

    def test_progressive_worker_and_alert_history(self):
        with TemporaryDirectory() as d:
            db = History(Path(d)/'history.sqlite')
            job = ReviewJob('test', deepcopy(DEFAULT))
            scores = iter([np.eye(8)[2], np.eye(8)[2], np.eye(8)[0]])
            analyze(job, fixture_video(), db, loader=lambda: None,
                    predictor=lambda frames, **kwargs: (next(scores),None,.1))
            data = job.snapshot()
            self.assertEqual(data['status'],'Complete',data)
            self.assertEqual([r['label'] for r in data['rows']],['Robbery','Robbery','Normal'])
            self.assertEqual(len(db.rows()),1)
            self.assertEqual(data['alerts'][0]['start'],0.)
            self.assertEqual(data['through'],5.)

    def test_missing_weights_can_never_create_predictions(self):
        with TemporaryDirectory() as d:
            job = ReviewJob('test', deepcopy(DEFAULT))
            db = History(Path(d)/'history.sqlite')
            def fail(): raise FileNotFoundError('model.safetensors missing')
            analyze(job,fixture_video(),db,loader=fail,
                    predictor=lambda *a,**kw:self.fail('Predictor must not run'))
            data=job.snapshot()
            self.assertEqual(data['status'],'Unavailable')
            self.assertIn('missing',data['detail'])
            self.assertEqual(data['rows'],[])
            self.assertFalse(db.rows())

    def test_static_windows_are_uncertain_without_inference(self):
        with TemporaryDirectory() as d:
            job=ReviewJob('test',deepcopy(DEFAULT))
            analyze(job,fixture_video(duration=2,static=True),History(Path(d)/'db.sqlite'),
                    loader=lambda:None,predictor=lambda *a,**kw:self.fail('Frozen view was classified'))
            self.assertEqual(job.status,'Complete',job.snapshot())
            self.assertEqual(job.rows[0]['label'],'Uncertain')
            self.assertIsNone(job.rows[0]['score'])

    def test_context_mode(self):
        if not (ai.ROOT/'head.safetensors').is_file():
            self.skipTest('Requires the private tuned head')
        with TemporaryDirectory() as d:
            job=ReviewJob('test',deepcopy(DEFAULT),'context')
            x=np.random.default_rng(9).normal(size=(3,1024)).astype('float32')
            iterator=iter(x)
            with patch('src.review_engine.activity.scene_gate',return_value=(np.array([.9,.9,.2]),.7)):
                analyze(job,fixture_video(),History(Path(d)/'db.sqlite'),loader=lambda:None,
                        predictor=lambda *a,**kw:(np.eye(8)[1],next(iterator),.1),
                        verify_head=ai.verify_head)
            self.assertEqual(job.status,'Complete',job.snapshot())
            self.assertEqual([r['label'] for r in job.rows],['Fighting','Fighting','Uncertain'])
            self.assertEqual(job.rows[-1]['candidate'],'Fighting')

    def test_cancellation_after_inference(self):
        with TemporaryDirectory() as d:
            job=ReviewJob('test',deepcopy(DEFAULT))
            def stop(*args,**kwargs):
                job.stop.set()
                return np.eye(8)[2],None,.1
            analyze(job,fixture_video(),History(Path(d)/'db.sqlite'),loader=lambda:None,predictor=stop)
            self.assertEqual(job.status,'Stopped')
            self.assertEqual(job.rows,[])
