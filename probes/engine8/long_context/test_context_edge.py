import unittest
from context_edge import check


def example():
    n = (1 << 20) - 256
    return [dict(run=1, case=i, input=x, received_input=x, limit=1 << 20,
                 sent=256, requested=256, cached=0 if i < 2 else x-128,
                 length_stop=1, preemptions=0, returns=49, drafts=48, draft_tokens=240,
                 verified=240, accepted=211, same_input=int(i == 2), same_output=int(i == 2))
            for i, x in enumerate((n-6, n, n))]


class Edge(unittest.TestCase):
    def test_length(self):
        r = check(example())
        self.assertEqual(r['total'], 1048576)
        self.assertTrue(r['same_output'] and r['same_counters'])

    def test_reject(self):
        for key, wrong in (('limit', 525440), ('sent', 255), ('received_input', 128),
                           ('length_stop', 0), ('preemptions', 1), ('same_input', 0),
                           ('draft_tokens', 239), ('cached', 0), ('accepted', 220)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r = example()
                r[2][key] = wrong
                check(r)

    def test_content_separate(self):
        rows = example()
        rows[2].update(same_output=0, accepted=210)
        r = check(rows)
        self.assertFalse(r['same_output'] or r['same_counters'])
