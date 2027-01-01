import unittest
from kv_replay import coverage, rows
from scatter_probe import draft_plan
from scatter_report import summary


class TestDraftReplay(unittest.TestCase):
    def test_slots(self):
        for plane, sizes in draft_plan():
            self.assertEqual(sizes, tuple(b * (6 if plane.flat else 5) for b in (1, 2, 4, 8)))
            self.assertLess(plane.blocks * plane.page, 2**31)
            for size in sizes:
                for phase in range(3):
                    coords = plane.coords(size, phase)
                    valid = [(p, q) for p, q in coords if p >= 0]
                    self.assertEqual(len(valid), len(set(valid)))
                    for p, q in valid:
                        self.assertEqual(divmod(p * plane.page + q, plane.page), (p, q))
        _, *data = summary(draft=True)
        self.assertEqual([sum(row[i] for row in data) for i in range(5, 10)],
                         [32, 96, 1100, 880, 136])

    def test_paired(self):
        observations = list(rows('kv_calls.csv'))
        table = {x[0]: x[1:] for x in coverage(observations)}
        self.assertEqual(table[3083][:6], [115, 28, 192, 192, 0, 0])
        for run in table:
            if run != 3083:
                self.assertEqual(table[run][:6], [115, 28, 192, 192, 192, 192])

    def test_invalid(self):
        observations = list(rows('kv_calls.csv'))
        for change in [dict(matched_outputs=0), dict(same_counts=0), dict(input=1),
                       dict(case=1), dict(high=10**9), dict(draft_ranks=9)]:
            with self.assertRaises(ValueError):
                list(coverage([dict(observations[0], **change), *observations[1:]]))
        with self.assertRaises(ValueError):
            list(coverage(observations[1:]))
