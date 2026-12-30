import unittest

from operators import clean, windows


class Fast8Trace(unittest.TestCase):
    def cycles(self, bridge_count):
        names = ['prepare_dflash_inputs'] + ['lx_paged_swa'] * 3
        names += ['lx_paged_prefix'] * 10
        names += [clean('_Z9bridge147ILi6ELb0ELi2ELb0EEvPh')] * (bridge_count - 3)
        names += [clean('_Z9bridge147ILi6ELb1ELi1ELb1EEvPh')] * 3
        names += ['hop8', 'not_bridge147', 'Z9bridge147ILi5E']
        return [(float(i), k, 0.5) for i, k in enumerate(names * 8)]

    def test_mixed_paged_and_fused_attention(self):
        result = windows(self.cycles(30))
        self.assertEqual(len(result), 6)
        for duration, records in result:
            self.assertEqual(duration, 47)
            self.assertEqual(records[0][1], 'lx_paged_prefix')

    def test_reject_incomplete_or_extra_layers(self):
        for count in (29, 31):
            with self.assertRaisesRegex(ValueError, 'Too few complete'):
                windows(self.cycles(count))

    def test_bitmap_overlap_requires_both_branches(self):
        from operators import main_intervals
        target = [(0, 'Z21lxr_ffn_gate_route_t6', 1),
                  (1, 'DynamicQuantV2', 1), (1, 'Z9lx_e17_upILj5120', 4),
                  (2, 'lx_share_limited_up', 2), (4, 'DequantSwigluQuant', 1),
                  (5, 'lx_e15_pack', 1), (5, 'Z4sd84', 2),
                  (6, 'lx_ep8_gemmILj2304', 3), (9, 'epjoin10lx_ep8_sum', 1)]
        draft = [(0, 'lxr_ffn_gate', 1), (1, 'MoeGating', 1),
                 (1, 'DynamicQuantV2', 1), (2, 'lx_share_up', 2),
                 (2, 'lx_ep8_dispatch', 1), (3, 'lx_ep8_gemmILj5120', 2),
                 (4, 'DequantSwigluQuant', 1), (5, 'lx_share_down', 2),
                 (5, 'lx_ep8_merge', 1), (6, 'lx_ep8_gemmILj2304', 3), (9, 'lx_ep8_sum', 1)]
        rows = [(10*i+t, k, u) for i in range(43)
                for t, k, u in (target if i < 40 else draft)]
        meta = {}
        trimmed = main_intervals([(430, rows)], meta)
        self.assertEqual(len(trimmed[0][1]), 40*5 + 3*7)
        self.assertEqual(meta['shared_records_per_cycle'], 172)
        self.assertAlmostEqual(meta['shared_concurrent_ms'], .258)
        for bad in (rows[1:], rows[:5] + rows[6:], rows[:-1]):
            data = {}
            self.assertEqual(main_intervals([(430, bad)], data), [(430, bad)])
            self.assertEqual(data, {})
