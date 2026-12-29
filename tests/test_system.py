import unittest
from src.vision import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.m=Monitor()
    def path(self,points):
        for t,p in enumerate(points):
            self.m.step([p],t/5)
        return [e[2] for e in self.m.events]
    def test_directions(self):
        self.assertEqual(self.path([(.5,y) for y in [.42,.51,.55,.54,.47]]),["Entry","Exit"])
    def test_jitter(self):
        self.assertEqual(self.path([(.5,y) for y in [.46,.51,.49]]),[])
    def test_zones(self):
        self.m.step([(.1,.3),(.4,.4),(.6,.2)],0)
        self.assertEqual((self.m.bench,self.m.queue),(1,2))
    def test_room(self):
        self.assertEqual(self.path([(x,.5) for x in [.71,.8,.81,.73,.79]]),["Room entry"]*2)
    def test_missing(self):
        self.m.step([(.4,.44)],0)
        self.assertEqual(self.m.step([(.4,.56)],2),[2])
        self.assertFalse(self.m.events)
    def test_association(self):
        self.m.step([(.2,.2),(.6,.3)],0)
        self.assertEqual(self.m.step([(.61,.31),(.19,.19)],.1),[2,1])
    def test_capacity(self):
        self.assertEqual(storage(2,30,300),(972,22.5))
    def test_daily(self):
        self.assertEqual(storage(2,1,300),(32.4,.75))
    def test_no_events(self):
        self.assertEqual(storage(2,1,0),(32.4,0))
    def test_one_clip(self):
        self.assertEqual(storage(2,1,1)[1]*1000,2.5)
    def test_photo(self):
        frame=cv2.imread("assets/bus.jpg")
        ids=process(frame,self.m,0)
        print("Photo detections",len(ids))
        self.assertGreaterEqual(len(ids),2)
if __name__=="__main__":
    unittest.main(verbosity=2)
