import unittest
from route_frames import split, batches, table


class TestRoutes(unittest.TestCase):
    def test_sharding(self):
        self.assertEqual(split(48, 1), (1, (1, 1, 1, 1, 1, 1, 0, 0)))
        self.assertEqual(split(16, 4), (3, (3, 3, 3, 3, 3, 3, 2, 0)))
        self.assertEqual(batches(48, 6), 8)
        self.assertEqual(batches(16, 5), 8)
        for e, b, n, local, pad, *valid in list(table())[1:]:
            self.assertEqual(batches(e, local), b)
            self.assertEqual(n + pad, 8 * local)
            self.assertEqual(sum(valid), n)
            self.assertTrue(0 <= pad < 8)
        with self.assertRaises(ValueError):
            batches(48, 4)
        with self.assertRaises(ValueError):
            split(48, 3)


def check_tensors():
    import torch
    from route_frames import merge

    for e, b, n, local, pad, *valid in list(table())[1:]:
        layers = 40 if e == 48 else 3
        full = torch.arange(layers * local * 8).reshape(layers, 8 * local, 1)
        parts = list(full.chunk(8, dim=1))
        masks = [(torch.arange(local) < v).repeat(layers, 1) for v in valid]
        assert torch.equal(merge(parts, e, b, masks), full[:, :n])
        masks[0][0, 0] = False
        with unittest.TestCase().assertRaises(ValueError):
            merge(parts, e, b, masks)
    print('8 reconstructed tensors and invalid mask checks passed')


if __name__ == '__main__':
    check_tensors()
