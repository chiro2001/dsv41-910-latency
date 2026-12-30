import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import grid24
import headroom
import pair_report
from replica_budget import bounds
from owner_plan import plan, verify


class TestGridSwitch(unittest.TestCase):
    def test_stages(self):
        src = headroom.source()
        self.assertIn('active^tail', src)
        self.assertIn('if(GetBlockIdx()<18) a.wave18', src)
        self.assertEqual(src.count('void launch_wave('), 1)
        for size, width in ((18, 256), (24, 192)):
            block = src.split(f'void wave{size}(')[1].split('cursor-=cols;')[0]
            self.assertEqual(block.count(f'{size}u'), 2)
            self.assertIn(f'W=={width}', block)
            self.assertNotIn('GetBlockNum()', block)
            self.assertEqual(size*width, 4608)

    def test_staging(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)/'bitmap'
            grid24.stage(dst)
            self.assertIn('4608,192,1280,256,209>', (dst/'up.asc').read_text())
            self.assertIn('grid==24', (dst/'rfhost.cpp').read_text())
            self.assertIn('w1_grid=24', (dst/'bitmap910.py').read_text())
            with self.assertRaises(FileExistsError):
                grid24.stage(dst)

    def test_replica_bound(self):
        many = np.arange(36).reshape(1, 1, 6, 6).repeat(40, 1)
        stats = bounds(many, many)
        self.assertEqual([item['mean_peak'] for item in stats.values()], [36, 34, 33, 32, 32, 18, 5])
        repeated = np.arange(6).reshape(1, 1, 1, 6).repeat(6, 2).repeat(40, 1)
        stats = bounds(repeated, repeated)
        # Six rows per expert cannot fit the four-row mailbox.
        self.assertEqual(stats['all_pair_four_rows']['mean_peak'], 6)
        self.assertEqual(stats['all_pair']['mean_peak'], 3)

    def test_owner_round_trip(self):
        copies = np.array([[0, 1, 2], [47, 46, 45]])
        # A partner's genuine slot zero must not collide with replica 48.
        ids = np.arange(36).reshape(6, 6)
        ids[-1, -1] = 48
        self.assertEqual(verify(ids, copies, 0), 3)
        compute, _, _, _, _, _ = plan(ids, copies, 0)
        self.assertEqual((compute[1, 0], compute[1, -1]), (48, 0))
        self.assertEqual(verify(ids, copies, 3), 0)
        self.assertEqual(verify(383-ids, copies, 3), 3)
        ids[:4, 0] = 0
        self.assertEqual(verify(ids, copies, 0), 4)
        ids[4, 0] = 0
        self.assertEqual(verify(ids, copies, 0), 2)
        with self.assertRaises(ValueError):
            verify(ids*0, copies, 0)

    def test_pair_report(self):
        row = dict(generation=10, checked=40, moved=0, times=[[2], [1], [3], [4]],
                   waits=[[0, 1, [[0]*7]*4]]*40)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            def save(i):
                (path/f'rank{i}.json').write_text(json.dumps(row))
            save(0)
            save(1)
            self.assertEqual(pair_report.summarize(path)['wins'], 0)
            row['grid_test'] = True
            save(0)
            with self.assertRaises(ValueError):
                pair_report.summarize(path)
            save(1)
            stats = pair_report.summarize(path)
            self.assertEqual(stats['wins24'], [1, 0])
            self.assertNotIn('wins', stats)
