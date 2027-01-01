import unittest

from context_repeat import check


class ContextRepeat(unittest.TestCase):
    def setUp(self):
        self.data = [dict(run=1, input=n, temperature=t, order=i, cached=(n-128 if i else 0),
                          requested=256, sent=256, length_stop=1, preemptions=0, same_prompt=1,
                          first_diff_vs_previous=[-1, 1 if t else 0, 0][i],
                          matched_prior=1 if t else -1, drafts=44, proposed=220,
                          returns=-1 if n == 131072 and t else 45,
                          verified=220 if n == 131072 else 218, accepted=212 if i else 211)
                     for n in (131072, 1048320) for t in (0, 1) for i in range(3)]

    def test_compare(self):
        out = list(check(self.data))
        self.assertEqual(out[0], [131072, 0, 131328, 0, 211, 212, 0, 1])
        self.assertEqual(out[-1], [1048320, 1, 1048576, 1, 211, 212, 0, 1])

    def test_fail_closed(self):
        for key, value in [('first_diff_vs_previous', 1), ('accepted', 211),
                           ('cached', 0), ('sent', 255), ('order', 1), ('verified', 221), ('returns', 25),
                           ('same_prompt', 0), ('preemptions', 1), ('matched_prior', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(check(self.data[:-1] + [dict(self.data[-1], **{key: value})]))
        with self.assertRaises(ValueError):
            list(check(self.data[:-1]))
