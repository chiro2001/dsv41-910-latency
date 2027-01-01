"""检查共同窗口与首末速度使用各自的实发量和总时长。"""
from dataclasses import replace
import unittest

from stream_rates import ORDER, Stream, rates


def example():
    for i, b in enumerate(ORDER):
        for j in range(1, b+1):
            slow = b > 1 and j == 1
            joint_ns = 1_000_000_000 if i < 4 else 2_000_000_000
            yield Stream(1, 1048576, i, b, j, 256, 60 if slow else 43,
                         joint_ns + (500_000_000 if slow else 0),
                         43, 172 if slow else 255, joint_ns, 212*b - (17 if b > 1 else 0))


class Windows(unittest.TestCase):
    def test_rates(self):
        result = list(rates(reversed(list(example()))))
        self.assertEqual(len(result), 15)
        self.assertEqual(result[0][5:7], [170, 170])
        self.assertEqual(result[1][2:6], [2, 1, 400, 127.5])
        self.assertEqual(result[1][6:8], [round(344/3, 6), 4])
        self.assertEqual(result[1][-1], 10)
        self.assertEqual(result[-1][5:7], [170, 170])

    def test_long_output(self):
        # 首发一枚。短流随后返回 1023 枚，慢流在共同窗口后还须发出 303 枚。
        def extend(x):
            slow = x.intervals == 60
            return replace(x, output=1024, intervals=240 if slow else 180,
                           joint_intervals=180, joint_tokens=720 if slow else 1023,
                           batch_accepted=843*x.sessions - (60 if x.sessions > 1 else 0))
        data = list(map(extend, example()))
        rows = list(rates(data))
        self.assertEqual(rows[0][5:7], [682, 682])
        self.assertEqual(rows[1][5:8], [511.5, 480, 4])
        self.assertEqual(rows[1][-1], 10)
        data[:1] = list(example())[:1]
        with self.assertRaisesRegex(ValueError, '长度配置'):
            list(rates(data))

    def test_invalid(self):
        for changes in ({'output': 1024}, {'limit': 131072}, {'intervals': 58},
                        {'joint_tokens': 150}, {'joint_tokens': 256}, {'position': 2},
                        {'joint_intervals': 0}, {'elapsed_ns': 999}, {'batch_accepted': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                data = list(example())
                data[1] = replace(data[1], **changes)
                list(rates(data))

    def test_incomplete(self):
        data = list(example())
        for rows in ([], data[:-1], data+data, data[:1]+data[2:]):
            with self.assertRaises(ValueError):
                list(rates(rows))

    def test_count_changed(self):
        data = list(example())
        data[1] = replace(data[1], joint_tokens=173)
        with self.assertRaisesRegex(ValueError, '返回或接受计数变化'):
            list(rates(data))
