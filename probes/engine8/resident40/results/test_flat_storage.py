import unittest
import numpy as np
from flat_storage import layout, inverse, transpose, OWNER, HELPERS, QUARTER_BYTES, SELECTED


class Physical(unittest.TestCase):
    def test_sections(self):
        self.assertEqual(OWNER, HELPERS + SELECTED)
        self.assertEqual(OWNER, 48 * 5120 * 4608 // 2)
        for side in range(4):
            ids, undo = layout(side), inverse(side)
            self.assertEqual([ids[i] for i in undo], list(range(672)))
            self.assertEqual([undo[i] for i in ids], list(range(672)))
            self.assertEqual(ids[96:384], list(range(384, 672)))
            self.assertEqual(ids[:96], list(range(side, 384, 4)))
        for invalid in (-1, 4, True):
            with self.assertRaises(ValueError):
                layout(invalid)

    def test_bytes(self):
        src = np.random.default_rng(2321).integers(256, size=QUARTER_BYTES, dtype=np.uint8)
        packed = transpose(src)
        np.testing.assert_array_equal(src, transpose(packed, True))
        for plane in range(9):
            for slab in (0, 1, 38, 79):
                for k, n in ((0, 1), (63, 63), (12, 17), (33, 32)):
                    i = ((plane*80 + slab)*64 + k)*32 + n//2
                    j = (((plane//3*80 + slab)*3 + plane%3)*64 + n)*32 + k//2
                    self.assertEqual((src[i] >> (4*(n%2))) & 15, (packed[j] >> (4*(k%2))) & 15)
