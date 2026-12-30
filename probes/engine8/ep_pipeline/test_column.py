"""CPU checks for column scheduling, generated MIX code and replay evidence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from column_gen import source
from column_probe import reserve_output, schedule
from column_report import summarize, validate


class ColumnSchedule(unittest.TestCase):
    def test_stable_compaction_and_multiplicity(self):
        ids=np.tile(np.array([383,336,11,3,5,4],dtype=np.uint64),(40,6,1))
        tags,idx=schedule(ids,7,8)[0]
        np.testing.assert_array_equal(tags[:12],[6]*6+[47*256+6]*6)
        np.testing.assert_array_equal(idx[::6],np.arange(6)+6)
        np.testing.assert_array_equal(idx[1::6],np.arange(6))
        self.assertTrue((idx.reshape(6,6)[:,2:]==-1).all() and (tags[12:]==-1).all())
        groups=np.stack([schedule(ids,r,8)[:,1] for r in range(8)])
        self.assertTrue(((groups>=0).sum(0)==1).all())
        np.testing.assert_array_equal(schedule(ids,0,1),schedule(ids,0,8))
        self.assertTrue((schedule(ids,1,2)==-1).all())

    def test_extreme_ties(self):
        ids=np.tile((np.arange(36)%8*48).reshape(6,6),(40,1,1))
        for r in (0,1):
            np.testing.assert_array_equal(schedule(ids,r,2),schedule(ids,r,8))

    def test_invalid_schedules(self):
        ids=np.tile(np.arange(6),(40,6,1))
        bad=ids.astype(np.uint64)
        bad[0,0,0]=np.iinfo(np.uint64).max
        for data in (ids[:1],ids.astype(float),ids-1,ids+379,ids%5,bad):
            with self.assertRaises(ValueError):
                schedule(data,0,1)
        for rank,group in ((0,4),(1,1),(-1,2),(8,8),(0,True)):
            with self.assertRaises(ValueError):
                schedule(ids,rank,group)

    def test_output_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ('log1.npy','rank0.json'):
                (root/name).touch()
                with self.assertRaises(ValueError):
                    reserve_output(root)
                (root/name).unlink()
            reserve_output(root)
            with self.assertRaises(FileExistsError):
                reserve_output(root)

    def test_optimized_python_rejected_before_device_setup(self):
        result=subprocess.run([sys.executable,'-B','-O','-c','import column_probe; column_probe.main(None)'],
                              cwd=Path(__file__).parent,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Run without -O',result.stderr)

    def test_generated_launch_contract(self):
        for peers in (1,2,8):
            src=source(peers)
            launch=src.split('extern "C" void column_run')[-1]
            self.assertEqual(launch.count('<<<'),8)
            self.assertEqual(launch.count('col::column<'),6)
            for mode in range(1,7):
                self.assertIn(f'col::column<{peers},{mode}><<<20,nullptr,stream>>>',launch)
            self.assertIn('KERNEL_TYPE_MIX_AIC_1_2',src)
            self.assertIn('if(!notified)CrossCoreSetFlag<2,PIPE_FIX>(3)',src)
            self.assertIn('Mode==4?2:1',src)
            self.assertIn('state+300032+128*GetBlockIdx()',src)
            self.assertIn('state+300032+core*128',src)
        with self.assertRaises(ValueError):
            source(4)


def fixture(root,modes=7):
    row=dict(group=2,times=[[2.,1.]+[3.]*(modes-2)],checked=4*40*6*5120,
             calls=[13]+[14]*(modes-1))
    x=np.zeros((1,modes,40,60,16),dtype=np.int64)
    for m in range(1,modes):
        x[:,m,:,:20,:4]=np.arange(1,5)
        vec=x[:,m,:,20:(44 if m in (1,6) else 60),:]
        vec[...,:9]=[1,2,4,5,3 if m==4 else 0,6,7,8,9]
    for rank in range(2):
        (root/f'rank{rank}.json').write_text(json.dumps(row))
        np.save(root/f'log{rank}.npy',x,allow_pickle=False)
    return row,x


class ColumnReport(unittest.TestCase):
    def test_legacy_modes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for modes in (3,5,7):
                fixture(root,modes)
                stats=summarize(root)
                self.assertEqual(stats['wins'],[1]+[0]*(modes-2))
                self.assertEqual(stats['per_layer_delta_us'],[-25]+[25]*(modes-2))

    def test_missing_or_inconsistent_peer(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            row,_=fixture(root)
            rank=root/'rank1.json'
            rank.rename(root/'rank2.json')
            with self.assertRaises(ValueError):
                summarize(root)
            (root/'rank2.json').rename(rank)
            rank.write_text(json.dumps(dict(row,pairs=3)))
            with self.assertRaises(ValueError):
                summarize(root)
            fixture(root)
            (root/'log2.npy').touch()
            with self.assertRaises(ValueError):
                summarize(root)

    def test_bad_timing_and_counters(self):
        with tempfile.TemporaryDirectory() as td:
            row,_=fixture(Path(td),3)
            validate(dict(row,pairs=3))
            for bad in (dict(group=True),dict(pairs=2),dict(checked=0),dict(calls=[]),
                        dict(calls=[13,13,14]),dict(calls=[13.,14,14]),dict(calls=[9,10,10])):
                with self.assertRaises(ValueError):
                    validate(dict(row,**bad))
            for bad in (True,'2',np.inf,np.nan,-1,0):
                with self.assertRaises(ValueError):
                    validate(dict(row,times=[[1,bad,2]]))

    def test_invalid_diagnostic_clock(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            _,x=fixture(root)
            for mode,lane,mark in ((1,0,2),(4,20,4),(5,59,8),(6,43,7)):
                bad=x.copy()
                bad[0,mode,0,lane,mark]=0
                np.save(root/'log1.npy',bad,allow_pickle=False)
                with self.assertRaises(ValueError):
                    summarize(root)


if __name__=='__main__':
    unittest.main()
