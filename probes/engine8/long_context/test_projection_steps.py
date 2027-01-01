from dataclasses import replace
from types import SimpleNamespace
import unittest

from decode_clock import Frame, PARTS
from projection_steps import ORDER, compare, coverage, mixed_counts


def fixture():
    rows, ref = [], []
    for i, b in enumerate([1, 1, 1, 1, 8, *ORDER]):
        joint = 45
        tail = 0 if b == 1 else 10
        d = b*(joint-1) + tail
        rows.append(dict(case=i, sessions=b, matched=b, eager_calls=int(i == 4),
                         target_rows=(d+b)*1440, draft_rows=(d+2*b)*45, drafts=d,
                         verified=d*5, accepted=d*4, joint_frames=0 if i == 4 else joint,
                         tail_frames=0 if i == 4 else tail, audit_joint=0 if i == 4 else joint,
                         audit_tail=0 if i == 4 else tail, errors=0))
        if i >= 5:
            for k in range(b):
                ref.append(SimpleNamespace(run=3201, case=i, sessions=b,
                                           joint_intervals=joint-1, batch_accepted=4*d,
                                           intervals=joint-1+tail*int(k == 0)))
    return rows, ref


class Projection(unittest.TestCase):
    def test_coverage(self):
        rows, ref = fixture()
        self.assertEqual(coverage(rows, ref), dict.fromkeys(ORDER, 45))
        for key in rows[9]:
            data = list(rows)
            data[9] = dict(rows[9], **{key: rows[9][key]+1})
            with self.subTest(key=key), self.assertRaises(ValueError):
                coverage(data, ref)
        with self.assertRaises(ValueError):
            coverage(rows, ref[1:])
        with self.assertRaises(ValueError):
            coverage(rows[:-1], ref)

    def test_mixed(self):
        _, ref = fixture()
        self.assertEqual(mixed_counts(ref), dict.fromkeys(ORDER, 45))
        with self.assertRaises(ValueError):
            mixed_counts(ref[:-1])
        for key in ('sessions', 'case', 'joint_intervals'):
            data = [SimpleNamespace(**vars(x)) for x in ref]
            setattr(data[-1], key, 50)
            with self.subTest(key=key), self.assertRaises(ValueError):
                mixed_counts(data)

    def test_time(self):
        original = [Frame(b, i, 9000, (1000,)*len(PARTS), 1000,
                          *([10000]*4 if i != 45 else [0]*4))
                    for b in (1, 2, 4, 8) for i in range(1, 46)]
        def modified(f):
            values = list(f.parts)
            values[PARTS.index('target')] -= 500
            values[PARTS.index('query')] -= 200
            values[PARTS.index('input')] += 100
            return replace(f, span=sum(values), parts=tuple(values))
        sizes = dict.fromkeys(ORDER, 45)
        active = list(map(modified, original))
        for row in compare(sizes, original, active):
            self.assertEqual(row[-4:], (0.0006, 0.0005, 0.0002, -0.0001))
        with self.assertRaises(ValueError):
            list(compare(dict.fromkeys(ORDER, 44), original, active))
