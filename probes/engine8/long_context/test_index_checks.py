import unittest
import index_checks as ic


class IndexChecks(unittest.TestCase):
    def test_visibility(self):
        ids = [1, 3, 1, 0, -1, 2]
        self.assertEqual(ic.reference(ids, 4, 2), ([0, 1, 1, -1, -1, -1], 3))
        self.assertEqual(ic.reference(ids, 5, 2), ([0, 1, 1, 2, -1, -1], 4))
        self.assertEqual(ic.reference(ids, -1, 1), ([-1] * 6, 0))

    def test_long_slots(self):
        for layout, pages in ((ic.BASE, 31755), (ic.PAIR, 40274)):
            last = ic.validate_addresses(layout, pages)
            self.assertGreater(last, 2**32)
            self.assertLess(last, pages * layout.pages)
        rows, pos, slots = ic.examples(1048576, 8, 2, 0)
        self.assertEqual(len(rows), 48)
        self.assertEqual(pos[2:5], [1048575, -1, -1])
        self.assertEqual(slots[3:5], [-1, -1])
        for row, p, slot in zip(rows, pos, slots):
            self.assertEqual(len(row), 512)
            self.assertEqual(p % 128, slot % 128)
            self.assertLess(slot, 40274 * 128)
