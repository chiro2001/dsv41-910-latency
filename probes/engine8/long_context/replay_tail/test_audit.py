from .audit import audit,records
import unittest


class Coverage(unittest.TestCase):
    def test_summary(self):
        result=audit(*records())
        self.assertEqual(result['comparisons'],2048)
        self.assertEqual(result['after_first_ms'][1],14.89954)

    def test_invalid(self):
        c,t=records()
        for k,v in [('bytes',0),('max_key',133121),('comparisons',0),('elements',1),
                    ('output_diffs',1),('frames',63),('captures',2)]:
            with self.subTest(key=k),self.assertRaises(ValueError):audit({**c,k:v},t)
        for bad in (t[1:],t[::-1],[{**t[0],'maximum_us':'nan'}]+t[1:]):
            with self.assertRaises(ValueError):audit(c,bad)
