import unittest, tempfile, time
from unittest.mock import patch,MagicMock
from pathlib import Path
import numpy as np
from src import activity_model as ai
from src.alert_manager import Alerts, History, export, DEFAULT,evidence
from src.pipeline import Run,quality,window,decode
from src.vision import Monitor

class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db=History(Path(self.tmp.name)/'history.sqlite')

    def test_configuration(self):
        ai.verify(configs_only=True)
        self.assertEqual(ai.LABELS[4],'Shoplifting')

    def test_missing(self):
        with self.assertRaises(FileNotFoundError): ai.verify(Path(self.tmp.name))

    def test_decode(self):
        frames=list(decode(Path('sample.avi').read_bytes()))
        self.assertEqual(len(frames),10)
        self.assertEqual(frames[-1][0],1.125)

    def test_sampling(self):
        for n in (3,10,16,32):
            seq=window(list(range(n)))
            self.assertEqual((len(seq),seq[0],seq[-1]),(16,0,n-1))

    def test_temporal_rule(self):
        a=Alerts(DEFAULT)
        self.assertEqual(a.classify(np.ones(8)/8)[0],'Uncertain')
        a=Alerts(DEFAULT)
        s=np.eye(8)[2]
        self.assertFalse(a.classify(s)[2])
        self.assertTrue(a.classify(s)[2])
        self.assertFalse(a.classify(np.eye(8)[0])[2])

    def test_suppression(self):
        a=Alerts(DEFAULT)
        self.assertTrue(a.allowed('Long queue',2))
        self.assertFalse(a.allowed('Long queue',31))
        self.assertTrue(a.allowed('Long queue',32))

    def test_review_csv(self):
        self.db.add('Sample video',2,'Room entry')
        self.db.review(1,'Reviewed')
        self.assertIn('Reviewed',export(History(self.db.path).rows()))

    def test_quality(self):
        x=np.zeros((64,64),np.uint8)
        self.assertEqual(quality(x),'Low light')
        self.assertIn('obstruction',quality(x+120))
        self.assertIn('Blur',quality(x+np.arange(64,dtype=np.uint8)+60))

    def test_cleanup(self):
        with patch('src.pipeline.cv2.VideoCapture') as camera:
            camera.return_value.read.return_value=(False,None)
            r=Run('USB',1,DEFAULT,self.db)
            with patch.object(r.stop,'wait',return_value=False): r.capture()
            self.assertEqual(camera.return_value.release.call_count,4)
            self.assertTrue(r.done.is_set())

    def test_corrupt(self):
        for data in (b'corrupt',b''):
            r=Run('Upload video',data,dict(DEFAULT,activity=False),self.db).start()
            r.thread.join(10)
            self.assertIn('failed',r.status)

    def test_storage(self):
        with patch('src.alert_manager.shutil.disk_usage') as d:
            d.return_value.free=1
            self.assertEqual(evidence(DEFAULT,[]),'')
            with self.assertRaises(OSError): evidence(dict(DEFAULT,snap=True),[])

    def test_multiple_and_empty(self):
        m=Monitor()
        self.assertEqual(m.step([],0),[])
        m.step([(.25,.45),(.6,.45)],.1)
        m.step([(.25,.55),(.6,.55)],.3)
        self.assertEqual([x[2] for x in m.events],['Entry','Entry'])
        self.assertEqual(len(set(m.step([(.4,.5)]*20,.5))),20)

    def test_video_restart(self):
        for _ in range(2):
            r=Run('Sample video',Path('sample.avi').read_bytes(),dict(DEFAULT,activity=False,crowd=1),self.db).start()
            r.thread.join(90)
            print('Video:',r.status,r.decoded,r.processed,round(r.fps,2),'fps, last detection',round(r.latency*1000,1),'ms')
            self.assertEqual((r.status,r.processed),('Complete',10))
            self.assertEqual(sum(x['activity']=='Overcrowding' for x in self.db.rows()),_+1)

    def test_processor(self):
        from transformers import VideoMAEImageProcessor
        from src.activity_model import ROOT
        p=VideoMAEImageProcessor.from_pretrained(str(ROOT),local_files_only=True)
        pixels=p([np.zeros((224,224,3),np.uint8)]*16,return_tensors='pt').pixel_values
        self.assertEqual(tuple(pixels.shape),(1,16,3,224,224))

    @unittest.skipUnless((ai.ROOT/'model.safetensors').exists(),'V1 weights missing')
    def test_real_model(self):
        frames=[f for _,f,_ in decode(Path('sample.avi').read_bytes())]
        print('Parameters',ai.load()[2])
        scores,t=ai.predict(window(frames))
        print('V1 CPU',t,'s',scores)
        self.assertAlmostEqual(float(scores.sum()),1.,places=5)
