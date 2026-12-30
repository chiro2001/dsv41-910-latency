import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

import column_split as split
from column_view import select, relative


class TestSplit(unittest.TestCase):
    def test_sweep(self):
        src=split.source()
        for grid,batch in split.CONFIGS:
            self.assertIn(f'split{batch}::lx_ep8_sum<6,6,{grid//6},true><<<{grid},',src)
        self.assertEqual(src.count('down::lx_ep8_gemm<'),7)
        self.assertNotIn('col::column<',src)

    def test_timings(self):
        with TemporaryDirectory() as root:
            folder=Path(root)
            item=dict(group=8,checked=4*40*6*5120,pairs=3,calls=[13]*7,times=[[2,1,3,3,3,3,3]])
            for n in range(8):
                (folder/f'rank{n}.json').write_text(json.dumps(item))
            self.assertEqual(split.report(folder)['wins'],[0,1,0,0,0,0,0])
            item['calls'][-1]+=1
            (folder/'rank5.json').write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                split.report(folder)

    def test_relative_clocks(self):
        a=np.zeros((3,2,40,60,16),dtype=np.int64)
        a[...,0:9]=np.arange(10,19)
        a[0,...,8]+=10
        a[1,...,8]+=5
        x=np.stack([relative(a+rank*100) for rank in range(8)])
        out=select(x,1)
        self.assertEqual(out['step'],[[1]*40]*8)
        self.assertEqual(out['vec'][1][0][0],[0,1,2,3,5,6,7,13])
        x[1,1,1,7,32,2]=0
        with self.assertRaises(ValueError):
            select(x,1)
