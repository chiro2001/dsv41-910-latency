import unittest

from sender_place import slots


class SenderPlace(unittest.TestCase):
    def test_groups(self):
        eligible = tuple(range(1, 36, 2)) + tuple(range(36, 48))
        for start in range(25):
            self.assertEqual(slots(start), eligible[start:start+6])
            if start >= 6:
                self.assertEqual(slots(start, swap=True), slots(start))
        for args in ((25,), (-1,), (5, True)):
            with self.assertRaises(ValueError):
                slots(*args)

    def test_cross(self):
        from sender_place import send_map
        expected = sorted((t, r) for t in range(6) for r in range(8))
        for rank in range(8):
            for build in range(2889, 2895):
                jobs = send_map(build, rank)
                self.assertEqual(jobs, send_map(build+6, rank))
                self.assertEqual(len(jobs), 6 if build < 2892 else 12)
                self.assertEqual(sorted((t, p) for t, peers in jobs.values() for p in peers), expected)
            self.assertEqual(send_map(2890, rank), send_map(2891, rank))
            self.assertEqual(sorted(send_map(2894, rank)), list(range(36, 48)))
