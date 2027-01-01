import unittest

from context_tail import FIELDS, verify


def sample():
    records, refs = [], []
    for i in range(1, 14):
        edge = 7 <= i <= 12
        row = dict.fromkeys(FIELDS, 0)
        row.update(case=i, input=1048320 if edge else (1048314 if i == 13 else 131072),
                   sent=256, paired=1, target_graphs=49, draft_graphs=50,
                   drafts=48, verified=240, accepted=207)
        if edge:
            row.update(target_graphs=48, draft_graphs=53, min_remaining=1,
                       max_remaining=1, short_1=2, short_2=5, short_3=4, short_4=1,
                       native_calls_per_rank=160, drafts=51, verified=248, accepted=203)
        if i == 13:
            row.update(target_graphs=48, draft_graphs=49, short_1=2,
                       native_calls_per_rank=40, min_remaining=1, max_remaining=1)
        records.append(row)
        refs.append(dict(row, returns=53 if edge else 49))
    return records, refs


class Tail(unittest.TestCase):
    def test_tail(self):
        result = list(verify(*sample()))
        self.assertEqual(result[6][6:-1], [4, 12, 8, 248, 248])
        self.assertEqual(result[-1][6:-1], [1, 2, 1, 241, 240])
        self.assertEqual(result[6][-1], (48*40*36 + 53*3*15)*5120)
        self.assertEqual(result[0][6:9], [0, 0, 0])

    def test_invalid(self):
        for key in ('paired', 'target_graphs', 'draft_graphs', 'short_1', 'short_4',
                    'min_remaining', 'max_remaining', 'verified', 'accepted', 'cached',
                    'native_calls_per_rank', 'bit_errors'):
            rows, ref = sample()
            rows[6][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(verify(rows, ref))
        rows, ref = sample()
        with self.assertRaises(ValueError):
            list(verify(rows[:-1], ref))
        rows[12]['short_1'] = 3
        with self.assertRaises(ValueError):
            list(verify(rows, ref))
        rows[12]['short_1'] = 2
        rows[1].update(native_calls_per_rank=40, short_1=1)
        with self.assertRaises(ValueError):
            list(verify(rows, ref))
