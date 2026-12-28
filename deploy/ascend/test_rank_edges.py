import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from rank_edges import TAIL_EP, analyze, grouped, inspect, split
from rank_trace import summarize
from test_bench8 import synthetic_traces


class EdgeTests(unittest.TestCase):
    def test_holes_and_nested(self):
        rows = [(2,'MatMul',4),(3,'hcom_allGather',1),(4,'AivKernel',5),
                (13,'engram_host_uva_gather_dequant',8),(16,'resample',9)]
        v = split(rows,3,17)
        for k,us in dict(window=14, visible=10, gather=1, mm=3, aiv=5, uva=4, sample=1, uncovered=4).items():
            self.assertAlmostEqual(v[k], us/1000)

    def test_matching_cycles(self):
        traces = synthetic_traces()
        summary = summarize(traces)
        marks = [(i*880+801,'prepare_dflash_inputs',1) for i in range(9)]
        with patch('operators.windows', return_value=traces[0]):
            v = inspect(marks,summary,0)
            self.assertEqual(len(v[80]),6)
            self.assertAlmostEqual(grouped([[x for x,_ in v[80]]])['window'],.008)
            self.assertEqual(sum(k for _,k in v[80]),1)
            self.assertEqual(sum(k for _,k in v[87]),2)
            with self.assertRaisesRegex(ValueError,'disagree'):
                inspect(marks,summary,1)
        self.assertIsNone(grouped([[],[]]))

    def test_no_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            (d/'summary.json').write_text(json.dumps(dict(profile=TAIL_EP,length=128,tokens=96,
                                                           rank=0,rank_trace=True,cycles=7)))
            (d/'ranks.json').write_text(json.dumps(summarize(synthetic_traces())))
            result=analyze(d,TAIL_EP,128)
            self.assertAlmostEqual(result[80]['saved']+result[87]['saved'],result['other'])
            self.assertNotIn('full',result[80])
            self.assertAlmostEqual(result['cycle'],.88)
