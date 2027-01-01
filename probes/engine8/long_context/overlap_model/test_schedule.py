"""只用标量区间和已有请求审查数据，绝不启动模型。"""
import unittest

from . import schedule as p
from .calibrate import frames_for


class TestPipeline(unittest.TestCase):
    def setUp(self):
        s = p.Span(1,10,12,8,3,4,2,3,6,2,1)
        self.a = p.Frame((s,)*20,7)
        self.pair = [self.a,self.a]

    def test_cost_and_forks(self):
        for mode,windows,cost in [('serial',0,0),('one',1,4),('sparse',30,120),
                                  ('local',30,240),('front',30,300),('send',30,90),
                                  ('return',30,60),('exchange',30,150),('plus_tp',30,180)]:
            self.assertEqual(p.estimate(self.pair,mode),p.Estimate(934,cost,windows))
        self.assertEqual(p.estimate(self.pair,'local',forward_only=True).saved,120)
        self.assertGreater(p.estimate(self.pair,'free').saved,300)

    def test_lock_and_version(self):
        for mode in ('one','local','sparse','front'):
            steps = p.schedule(*self.pair,mode)
            p.validate(steps)
            with self.assertRaisesRegex(ValueError,'共享索引'):
                p.validate(steps,shared_slots=1)
            for bad in (steps[:-1],steps[:1]+steps,steps[-1:]+steps[:-1]):
                with self.assertRaises(ValueError):
                    p.validate(bad)
        with self.assertRaisesRegex(ValueError,'前块 KV'):
            p.validate([p.Lock((1,0,0,1))])
        with self.assertRaisesRegex(ValueError,'通信锁'):
            p.validate([p.Lock((0,2,4,1),(1,2,1,1))])
        with self.assertRaises(ValueError):
            p.schedule(*self.pair,'one',pick=14)

    def test_nonuniform_branches(self):
        b = self.a._replace(layers=tuple(s._replace(f=3) for s in self.a.layers))
        e = p.estimate([self.a,b],'local')
        self.assertEqual(e.saved,15*(3+8))
        self.assertEqual(p.net(e,2.,2.,1.,1),-61)
        self.assertEqual(p.net(e,1.5),82.5)
        for bad in (float('nan'),.5,-1):
            with self.assertRaises(ValueError):
                p.net(e,bad)
        self.assertAlmostEqual(p.memory()['explicit'],152.203125)

    def test_real_coverage(self):
        for run,length,mode,saved in ((3093,131072,'local',2.2577),(3100,131072,'exchange',.7669),
                                      (3093,524288,'sparse',5.9785),(3100,524288,'send',2.0419)):
            frames=frames_for(run,length)
            e = p.estimate(frames,mode)
            self.assertEqual(e.windows,30*(length//4096-1))
            self.assertAlmostEqual(e.saved/1e6,saved,places=4)
            self.assertLess(e.saved,p.estimate(frames,'free').saved)


if __name__=='__main__':
    unittest.main()
