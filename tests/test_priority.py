import unittest
import numpy as np
from src.alert_manager import Alerts,DEFAULT
from src.pipeline import frozen_clip,quality
class EdgeCases(unittest.TestCase):
    def test_switch(self):
        a=Alerts(DEFAULT)
        for i in [0,1,2,1,2,0]:
            self.assertFalse(a.classify(np.eye(8)[i])[2])
    def test_bad_scores(self):
        a=Alerts(DEFAULT)
        for bad in [np.zeros(8),np.ones(8),np.array([np.nan]*8),np.zeros(7),np.array([2,-1]+[0]*6)]:
            a.classify(np.eye(8)[2])
            with self.assertRaises(ValueError): a.classify(bad)
            self.assertFalse(a.classify(np.eye(8)[2])[2])
    def test_near_tie(self):
        a=Alerts(DEFAULT)
        for i in range(6):
            self.assertEqual(a.classify([0,.51,.49,0,0,0,0,0])[0],'Uncertain')
    def test_immobile(self):
        f=np.zeros((54,96,3),np.uint8)
        self.assertTrue(frozen_clip([f]*16))
        g=f.copy()
        g[8:12,10:16]=128
        self.assertFalse(frozen_clip([f]*15+[g]))
    def test_lighting(self):
        self.assertEqual(quality(np.zeros((54,96),np.uint8)),'Low light')
        self.assertEqual(quality(np.full((54,96),250,np.uint8)),'Possible obstruction')
        self.assertEqual(quality(np.tile(np.arange(96,dtype=np.uint8),(54,1))),'Blur or low detail')
