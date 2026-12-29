import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from src.pipeline import Run
from src.alert_manager import DEFAULT,History,evidence
from src.vision import Monitor

class Edges(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.db=History(self.folder/'test.sqlite')
        self.frame=cv2.imread('assets/bus.jpg')

    def test_recording(self):
        frames=[cv2.resize(self.frame,(160,160))]*16
        names=evidence(dict(DEFAULT,snap=True,clip=True),frames,self.folder).split(', ')
        self.assertEqual(len(names),2)
        self.assertTrue(all((self.folder/n).stat().st_size>100 for n in names))
        video=cv2.VideoCapture(str(self.folder/names[1]))
        try: self.assertTrue(video.read()[0])
        finally: video.release()

    def test_overload(self):
        run=Run('USB',1,DEFAULT,self.db)
        with patch('src.pipeline.cv2.VideoCapture') as cam:
            cam.return_value.read.side_effect=[(True,self.frame)]*10+[(False,None)]*4
            with patch.object(run.stop,'wait',return_value=False): run.capture()
            self.assertEqual(run.buffer.qsize(),2)
            self.assertEqual(run.dropped,8)

    def test_frozen(self):
        run=Run('Upload video',None,dict(DEFAULT,activity=False),self.db)
        with patch.object(run,'frames',return_value=iter([(0,self.frame.copy(),8),(4,self.frame.copy(),8)])):
            run.run()
        self.assertIn('Frozen',run.warning)

    def test_track_gaps(self):
        m=Monitor()
        m.step([(.1,.3),(.3,.3)],0)
        m.step([(.18,.3)],.2)
        ids=m.step([(.25,.3),(.15,.3)],.4)
        self.assertEqual(set(ids),{1,2})
        self.assertEqual(m.step([(.9,.9)],.5),[3])

    def test_invalid_image(self):
        run=Run('Upload image',b'broken',DEFAULT,self.db)
        run.run()
        self.assertIn('failed',run.status)

    def test_meta_architecture(self):
        import torch
        from transformers import VideoMAEConfig,VideoMAEForVideoClassification
        config=VideoMAEConfig.from_pretrained('models/VideoMAE',local_files_only=True)
        with torch.device('meta'):
            model=VideoMAEForVideoClassification(config)
        self.assertEqual(tuple(model.classifier.weight.shape),(8,1024))
        count=sum(p.numel() for p in model.parameters())
        print('Architecture only (meta device):',count)
        self.assertLess(abs(count-303870000),100000)
