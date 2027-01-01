import unittest
from expert_tiles import DIMS, WIDTH, plan, replay


class TileChecks(unittest.TestCase):
    def test_alignment(self):
        for count, (t, k) in DIMS.items():
            for b in (1, 2, 4, 8):
                n, rows, topk, pitch = plan(count, t * b)
                self.assertEqual((n, rows, topk), (b, t, k))
                self.assertEqual(pitch * 4 % 32, 0)
                self.assertTrue(t * k <= pitch < t * k + 8)
        for invalid in ((48, 0), (32, 6), (48, 7), (16, 15), (16, 80)):
            with self.assertRaises(ValueError):
                plan(*invalid)


def tensor_checks():
    """Requires PyTorch. The callback checks the exact rows with no model or accelerator."""
    import torch
    for count, (t, k) in DIMS.items():
        for b in (1, 2, 4, 8):
            n = b * t
            host = torch.arange(n * WIDTH + 1, dtype=torch.int32).to(torch.bfloat16)
            x = host[1:].view(n, WIDTH)
            ids = torch.arange(k * n + 1, dtype=torch.int64)[1:].view(n, k) % (8 * count)
            prob = torch.arange(k * n, dtype=torch.bfloat16).view(k, n).t()
            seen = []

            def compute(h, labels, p):
                tile = len(seen)
                span = slice(tile * t, (tile + 1) * t)
                assert torch.equal(h, x[span])
                assert torch.equal(labels, ids[span].int())
                assert torch.equal(p, prob[span].float())
                seen.append(tile)
                return h.clone()

            y = replay(x, ids, prob, count, compute)
            assert torch.equal(y, x) and seen == list(range(b))
    print('8 tensor layouts passed')


if __name__ == '__main__':
    tensor_checks()
