import tempfile
import unittest
from pathlib import Path
import numpy as np

import branch_clock
import branch_report
from test_edge import traces
from online_engine import scatter


class TestBranch(unittest.TestCase):
    def test_stage(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            branch_clock.stage(path)
            self.assertIn('<<<24,nullptr,stream>>>', (path/'route.asc').read_text())
            self.assertIn('log,60,0', (path/'route.asc').read_text())
            self.assertIn('65, 80, 16', (path/'branch_route.py').read_text())
            self.assertIn('clock.flush(log,68+id)', (path/'lower.asc').read_text())
            self.assertIn('clock.flush(log,60+GetBlockIdx())', (path/'upper.asc').read_text())
            self.assertIn('clock.flush(log,id+20)', (path/'gate.asc').read_text())
            self.assertIn('epoch&63))*72+lane', (path/'branch.h').read_text())
            src=scatter()
            start=src.index('#ifdef EP_SKIP_EMPTY')
            end=src.index('#endif',start)
            self.assertIn('epoch.SetValue(0,gen)', src[start:end])
            self.assertIn('if(!lane && n>0)', src[end:])

    def test_intervals(self):
        route, edge=traces()
        route=np.concatenate([route[...,:6,:],route],axis=-2)
        origin=route[...,0,1,None]-10
        branch=np.zeros((*route.shape[:3],72,5),dtype=np.int64)
        branch[...,:60,1]=origin-25
        branch[...,:60,4]=origin
        branch[...,60:66,1]=origin+20
        branch[...,60:66,4]=origin+45
        branch[...,66:,1]=origin+55
        branch[...,66:,4]=origin+95
        result=branch_report.summarize(route,edge,branch)
        self.assertEqual(result['samples'],80)
        self.assertEqual(result['long']['shared_late_count'],0)
        self.assertEqual(result['short']['shared_late_count'],80)
        self.assertEqual(result['short']['shared_late'],5)
        self.assertEqual(result['long']['ffn'],159)
        self.assertEqual(result['short']['reuse']['total'],1000)
        branch[0,0,0,-1,4]+=25
        with self.assertRaises(ValueError):
            branch_report.summarize(route,edge,branch)

    def test_offline_page(self):
        from branch_view import render
        page=render({'128':{'samples':1400},'2048':{'samples':1440}})
        self.assertNotIn('/*DATA*/',page)
        with self.assertRaises(ValueError):
            render({'128':{'samples':1400},'2048':{'samples':'private'}})
