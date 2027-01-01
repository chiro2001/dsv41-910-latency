from unittest import TestCase
from moe_pre import read, stats


class ExpertCheck(TestCase):
    def test_stages(self):
        result=list(stats(read()))
        self.assertEqual(result[0][:3],(3146,1,26))
        self.assertEqual(result[0][4],'ar0_out')
        self.assertEqual(result[0][-3:],(3840,128,3967))

    def test_tampering(self):
        for stage,key,value in [('ar0_in','different','1'),('scaled_routed','last','1'),
                                ('shared_gate_out','copies','7'),('ar0_out','rows','3841'),
                                ('add_out','relative_l2','nan'),('moe_out','different','222222')]:
            rows=read()
            next(r for r in rows if r['site']==stage)[key]=value
            with self.subTest(stage=stage),self.assertRaises(ValueError):
                list(stats(rows))
