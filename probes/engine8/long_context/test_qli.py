"""不加载设备库。检查原生边界、切片反例、调度覆盖和算子参数拼接。"""
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import qli_probe as probe
import qli_plan as plan
import qli_report as review


class Geometry(unittest.TestCase):
    def test_real_windows(self):
        for end in (8192, 16385, 131071, 131072, 524287, 524288):
            for n in plan.CHUNKS:
                for ratio in (1, 2):
                    past = end - n
                    parts = plan.split(past, n, ratio)
                    expected = [(past+i+1)//ratio for i in range(n)]
                    self.assertEqual(len(parts), 8)
                    self.assertEqual([p.visible(i) for p in parts for i in range(p.first, p.stop)], expected)
                    self.assertEqual(plan.work(past, n, ratio), sum(expected))
                    self.assertEqual(sum(plan.work(past+p.first, p.rows, ratio) for p in parts), sum(expected))

    def test_counterexamples(self):
        # 只切 Q 却留下全批键长，会让第一片看到未来位置。
        first = plan.split(0, 2048, 1)[0]
        wrong = plan.Slice(0, 256, 1, 2048, 0)
        self.assertEqual((first.visible(0), wrong.visible(0)), (1, 1793))
        # 丢掉 C2 奇数尾的余数，即使完整键数看似正确，部分行仍少一个可见键。
        first = plan.split(1, 2048, 2)[0]
        wrong = plan.Slice(0, 256, 2, first.keys, 0)
        self.assertEqual((first.visible(0), wrong.visible(0)), (1, 0))
        # 过时的短档排序哨兵 8192 与真实位置冲突。
        self.assertTrue(8192 < plan.split(8192, 2048, 1)[0].visible(0))

    def test_plan(self):
        records = list(plan.table())
        self.assertEqual(len(records), 7)
        for _, _, step, n, batch, rows, eligible, c1, c2, a, b, b1, b2 in records[1:]:
            self.assertIn(step, plan.CHUNKS)
            self.assertEqual((batch, rows, eligible), (1, n, n))
            self.assertEqual((a,b), (c1,c2))
            self.assertEqual((a,b), (n*(n+1)//2, 3*n*n//4))
            self.assertEqual((b1,b2), (n*7//8*2561*4, 3*n*7//8*512*4))

    def test_schedule(self):
        steps = [[2048, [[0,0,2048,0]]],
                 [2048, [[0,2048,6,5], [1,0,2042,0]]],
                 [6, [[1,2042,6,0]]], [0, []]]
        observed = plan.budget(2048, steps)
        self.assertEqual(observed[:4], [2048,2,4096,2048])
        self.assertEqual(observed[4:6], [2*v for v in observed[6:8]])
        events = [dict(event='begin', case=0, prompt=2048, batch=2),
                  dict(event='seal', case=0, steps=steps, limit=2048)]
        with patch.object(Path, 'open', return_value=io.StringIO(''.join(json.dumps(e)+'\n' for e in events))):
            self.assertEqual(list(plan.table('unused'))[1], ['schedule', 0, 2048, *observed])
        for bad in ([[2048, [[0,128,2048,0]]]], [[4096, [[0,0,2048,0], [0,0,2048,0]]]],
                    [[2047, [[0,0,2048,0]]]], [[2048, [[0,2048,2048,0]]]]):
            with self.assertRaises(ValueError):
                plan.budget(2048, bad)

    def test_reject(self):
        for past, n, r in ((-1,2048,1), (0,6,2), (0,512,1), (0,2048,4), (524288,2048,1)):
            with self.assertRaises(ValueError):
                plan.split(past,n,r)

class Rows:
    device = 'test'
    def __init__(self, n):
        self.n = n

    def __getitem__(self, part):
        return tuple(range(self.n)[part])


class OperatorABI(unittest.TestCase):
    def test_qli_call(self):
        n = 2048
        marker = object()
        for ratio in (2,1):
            def meta(*args, **kw):
                self.assertEqual(args, (32,1,128,512,2))
                self.assertEqual(kw['batch_size'], 1)
                self.assertEqual(kw['max_seqlen_k'], part.keys)
                self.assertEqual(kw['cu_seqlens_q'], (0, part.rows))
                self.assertEqual(kw['cmp_residual_k'], (1,) if ratio == 2 else None)
                return marker

            def qli(q, k, w, sf, ksf, topk, mode, **kw):
                self.assertEqual(q, w)
                self.assertEqual(q, sf)
                self.assertEqual((k, ksf, kw['block_table']), ('K', 'Kscale', 'table'))
                self.assertEqual((topk,mode), (512,2))
                self.assertIs(kw['metadata'], marker)
                self.assertEqual((kw['layout_q'],kw['layout_k']), ('TND','PA_BBND'))
                self.assertEqual(kw['max_seqlen_q'], part.rows)
                self.assertEqual(kw['candidate_mode'], 1 if ratio == 1 else 3)
                self.assertEqual((kw['candidate_topk_blocks'],kw['candidate_block_size']), (2048,8))
                self.assertEqual(kw['mask_mode'], 3)
                self.assertEqual(kw['cmp_ratio'], ratio)
                return q, None, 'cand', 'len'

            ops = NS(npu_quant_lightning_indexer_v2_metadata=meta, npu_quant_lightning_indexer_v3=qli)
            fake = NS(tensor=lambda x, **kw: x, int32='int32', ops=NS(_C_ascend=ops))
            data = Rows(n), 'K', Rows(n), Rows(n), 'Kscale', 'table'
            all_rows = []
            for part in plan.split(16385-n,n,ratio):
                values = probe.launch(fake, data, part)()
                self.assertEqual(len(values), 3 if ratio == 1 else 1)
                all_rows.extend(values[0])
            self.assertEqual(all_rows, list(range(n)))

    def test_post(self):
        for size in plan.CHUNKS:
            out = [[a,b] for a,b in plan.post_ranges(size)]
            self.assertEqual(out[0][0], 0)
            self.assertEqual(out[-1][1], size)
            self.assertEqual([i for a,b in out for i in range(a,b)], list(range(size)))
            self.assertTrue(all((b-a) * 512 <= 1024 * 512 for a,b in out))


class TestReview(unittest.TestCase):
    def mocked(self):
        return [dict(end=e, rows=n, ratio=r, style=s, seed=1017, rounds=4,
                     raw_diff=[[0,0]] * (3 if r == 1 else 1),
                     ordered_diff=[[0,0],[0,0]], post_diff=[[0,0],[0,0]],
                     qli_exact=True, post_exact=True, receive_per_rank=plan.gathered_bytes(n, r),
                     qli_us=[100] + [48] * 7 + [60 if s == 'random' else 64], post_us=[20, 21])
                for e,n,r,s in probe.cases('quick',2048)]

    def test_c2(self):
        records = [r for r in self.mocked() if r['ratio'] == 2]
        with self.assertRaises(ValueError):
            review.collect(records, 'quick', 2048)
        self.assertEqual(len(review.collect(records, 'quick', 2048, c2_only=True)), 2)

    def test_budget(self):
        records = self.mocked()
        result = review.collect(records, 'quick', 2048)
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0][5:-1], [1,36,1,-1])
        records[1].update(raw_diff=[[2,1]], qli_exact=False, qli_us=[])
        self.assertEqual(review.collect(records, 'quick', 2048)[0][5:-1], [0,None,1,-1])

    def test_reject(self):
        for field, value in [('qli_us',[1]), ('qli_exact',False), ('post_diff',[[0,1],[0,0]]),
                             ('ordered_diff',[[2,1],[0,0]]), ('seed',77), ('style','unseen')]:
            records=self.mocked()
            records[1][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                review.collect(records,'quick',2048)
        with self.assertRaises(ValueError):
            review.collect(self.mocked()[:-1], 'quick', 2048)


if __name__ == '__main__':
    unittest.main()
