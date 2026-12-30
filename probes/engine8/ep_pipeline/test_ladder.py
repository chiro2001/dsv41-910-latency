from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np
from ladder import workload,source
from column_probe import schedule
from ladder_report import report


class TestLadder(unittest.TestCase):
    def test_nested_owners(self):
        rng=np.random.default_rng(13)
        ids=np.stack([rng.choice(384,6,replace=False) for _ in range(240)]).reshape(40,6,6)
        fixed=workload(ids,0,1,False)
        for n in (1,2,4,8):
            shards=[]
            for rank in range(n):
                a=workload(ids,rank,n,False)
                if n==8:
                    np.testing.assert_array_equal(a,schedule(ids,rank,8))
                np.testing.assert_array_equal(fixed,workload(ids,rank,n,True))
                shards.append(a)
            self.assertTrue(np.any(np.all(np.stack(shards)==fixed,axis=(2,3)),axis=0).all())

    def test_sources(self):
        for n in (1,2,4,8):
            s=source(n)
            self.assertEqual(s.count('down::lx_ep8_gemm<'),3)
            self.assertEqual(s.count('<<<24,nullptr,stream>>>'),3)
            self.assertIn('namespace ladder0',s)
            if n==4:
                self.assertEqual(s.count('constexpr int P=4;'),2)

    def test_paired(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            sample=dict(group=1,times=[[1,2,1],[3,5,2]],pairs=3,calls=[22]*3,checked=5*40*6*5120,
                        ladder='local-batch4-batch7',routes='0'*64)
            (path/'rank0.json').write_text(json.dumps(sample))
            self.assertEqual(report(path)['bucket']['overhead_us'],[2000,-1000])
            sample['checked']-=1
            (path/'rank0.json').write_text(json.dumps(sample))
            with self.assertRaises(ValueError):
                report(path)
