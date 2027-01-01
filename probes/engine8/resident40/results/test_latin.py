import unittest

from latin import BASE, B, C, CASES, REPLAY, SCREEN, SEEDS, SLOTS, SOURCES, aliases, report


class Latin(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(aliases(SLOTS, SOURCES)[BASE], (BASE, 2109, 2111))
        with self.assertRaises(ValueError):
            aliases(SLOTS, SOURCES[:3] * 3)
        with self.assertRaises(ValueError):
            aliases(SLOTS, SOURCES[:-1])
        with self.assertRaises(ValueError):
            aliases(SLOTS[:3] * 3, SOURCES)

    def test_row_and_column_bias(self):
        frames = {}
        for i, seed in enumerate(SEEDS):
            for key in CASES:
                frames[SCREEN, seed, *key] = {BASE: (100, 101), B: (99, 100), C: (105, 106)}
                replay = {}
                for n, (slot, source) in enumerate(zip(SLOTS, SOURCES, strict=True)):
                    value = 100 + 3 * (n // 3) + 8 * (n % 3) - {BASE: 0, B: i, C: -1}[source]
                    replay[slot] = (value, value + 1)
                frames[REPLAY, seed, *key] = replay
        rows = list(report(frames))
        self.assertEqual(len(rows), 16)
        for row in rows:
            self.assertEqual(row[4:8], (1, 1.5, 3, 0) if row[0] == B else (-5, -1, 0, -1))
            self.assertGreater(row[-2], 0)

    def test_early_release(self):
        import csv
        from pathlib import Path
        from latin_release import balanced, forecast, ORDERS, SLOTS, SOURCES

        folder = Path(__file__).resolve().parent
        with (folder / "latin-2301.csv").open() as stream:
            data = csv.reader(stream)
            next(data)
            self.assertEqual(list(data), [list(map(str, row)) for row in balanced(folder)])
        cases = list(forecast(folder))
        self.assertEqual([r[0] for r in cases], [128, 2048])
        for _, base, first, balanced_ms in cases:
            self.assertLess(max(first, balanced_ms), base)
        with self.assertRaises(ValueError):
            list(report({}, ORDERS, SLOTS[::-1], SOURCES))
        with self.assertRaises(ValueError):
            aliases(SLOTS, SOURCES, [BASE, BASE, BASE])
