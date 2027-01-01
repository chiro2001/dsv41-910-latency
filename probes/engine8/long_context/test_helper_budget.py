import unittest
from helper_budget import BASE, PAIR, EXPERT_BYTES, FULL_COPY, LAYERS, LOCAL, SHARD_BYTES, reserve


class TestHelperBudget(unittest.TestCase):
    def test_physical_weights(self):
        self.assertEqual(EXPERT_BYTES, 5120 * 576 * 4)
        self.assertEqual(FULL_COPY, 15.8203125 * 2**30)
        self.assertEqual(LOCAL * LAYERS, 1920)

    def test_full_batch(self):
        self.assertIsNone(reserve(BASE, 31755, 524288, 8)[1])
        delta, count = reserve(PAIR, 40274, 524288, 8)
        self.assertEqual(delta, 1425 * 426496)
        self.assertLessEqual(count * 3 * SHARD_BYTES, delta)
        self.assertGreater((count + 1) * 3 * SHARD_BYTES, delta)
        self.assertEqual(reserve(PAIR, 40274, 524288, 8, extra_blocks=1425), (0, 0))
        self.assertLess(reserve(PAIR, 40274, 131072, 8)[1], 1920)

    def test_observed_weights(self):
        from helper_budget import measured_weight_bytes, GIB
        values = measured_weight_bytes()
        self.assertEqual(values['w2_weight'] * 2, values['w1_weight'])
        extra = FULL_COPY + values['w1_weight_scale'] + values['w1_scale_bias']
        self.assertAlmostEqual(extra / GIB, 15.91919, places=5)
        self.assertAlmostEqual(sum(values.values()) / GIB, 31.91895, places=5)
