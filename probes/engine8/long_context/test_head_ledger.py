"""分块前向检查点使用合成行和标准库即可验证。"""
from unittest import TestCase

from head_ledger import Checkpoints


class Checks(TestCase):
    def test_order_and_coverage(self):
        tags = ('a', 'b')
        ledger = Checkpoints(tags, rows=4096)
        payload = bytes(range(256)) * 32
        for start in (0, 2048):
            for name in tags:
                ledger.put(name, start, 2048, 'bf16', (1,), payload[2*start:2*start+4096])
        first = ledger.seal()
        self.assertEqual((first['retained'], first['checked_bytes']), (64, 16384))
        ledger.put('b', 0, 4096, 'bf16', (1,), payload)
        other = bytearray(payload)
        for row in (127, 128, 129, 4095):
            other[2*row+1] ^= 128
        ledger.put('a', 0, 4096, 'bf16', (1,), other)
        result = ledger.seal()
        self.assertEqual(result['retained'], 0)
        self.assertEqual(result['changed'], {'a': [0, 128, 3968]})
        with self.assertRaises(ValueError):
            ledger.seal()

    def test_no_change(self):
        ledger = Checkpoints(['x'], rows=6, tile=2)
        for n in (6, 2):
            for i in range(0, 6, n):
                ledger.put('x', i, n, 'u8', (3,), bytes(range(3*i, 3*(i+n))))
            self.assertEqual(ledger.seal()['changed'], {})

    def test_missing(self):
        ledger = Checkpoints(['x', 'y'], rows=2, tile=1)
        ledger.put('x', 0, 2, 'u16', (2,), bytes(8))
        with self.assertRaises(ValueError):
            ledger.seal()

    def test_layout_mismatch(self):
        for key, offset, n, kind, dims, length in (
            ('z', 2, 2, 'u16', (2,), 8),
            ('x', 0, 2, 'u16', (2,), 8),
            ('x', 2, 4, 'u16', (2,), 16),
            ('x', 2, 1, 'u16', (2,), 4),
            ('x', 2, 2, 'f16', (2,), 8),
            ('x', 2, 2, 'u16', (1, 2), 8),
            ('x', 2, 2, 'u16', (2,), 9),
            ('x', 2, 2, 'u16', (2,), 12),
        ):
            ledger = Checkpoints(['x'], rows=4, tile=2)
            ledger.put('x', 0, 2, 'u16', (2,), bytes(8))
            with self.subTest(key=key, offset=offset, kind=kind, dims=dims, length=length):
                with self.assertRaises(ValueError):
                    ledger.put(key, offset, n, kind, dims, bytes(length))
