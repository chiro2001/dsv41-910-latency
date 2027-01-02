"""逐项拒绝把原生八会话主图、短尾或跳过的草稿算进覆盖。"""
import unittest
from dataclasses import replace

from projection_1024 import check, read, streams, times, load


class LongProjection(unittest.TestCase):
    def setUp(self):
        self.rows = list(read())
        self.base = list(streams(1024))

    def test_measured(self):
        self.assertEqual(check(self.rows, self.base), {1: 173, 2: 172, 4: 172, 8: 172})
        frames = list(load('projection_1024_frames.csv'))
        self.assertTrue(times(self.rows, self.base, frames))
        with self.assertRaises(ValueError):
            times(self.rows, self.base, frames[:-1])

    def test_wrong_coverage(self):
        for index, fields in ((3, {'target_rows': 151200+172*8*1440}),
                              (3, {'last_skip': 0}), (4, {'draft_rows': 66960+45}),
                              (1, {'eager_calls': 40}), (1, {'paired': 1}),
                              (2, {'returns': 200}), (0, {'errors': 1}),
                              (8, {'verified': 1140}), (9, {'remaining': 0}),
                              (8, {'partial': 3}), (9, {'eager_calls': 0}),
                              (8, {'target_rows': 326880+1440})):
            altered = list(self.rows)
            altered[index] = dict(altered[index], **fields)
            with self.subTest(index=index, fields=fields), self.assertRaises(ValueError):
                check(altered, self.base)

    def test_wrong_reference(self):
        bad = [replace(x, limit=525440) for x in self.base]
        for data, reference in ((self.rows[:-1], self.base), (self.rows, bad),
                                (self.rows, self.base[1:])):
            with self.assertRaises(ValueError):
                check(data, reference)
