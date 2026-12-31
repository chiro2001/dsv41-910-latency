"""只用合成专家号与激活构造 W1 现场。"""

import unittest

import numpy as np

from w1_frame import Difference, differences, unpack


def fixture():
    frames = {}
    for rank in range(8):
        words = np.zeros(57368, dtype="<i4")
        record = unpack(words)
        record["generation"][:] = rank // 4 + np.arange(36)
        ref = record["reference"]
        ref["s"][:] = 1
        ref["ids"][:] = -1
        ref["tags"][:] = -1
        route = ref["route"]
        rows = []
        for j in range(36):
            token, k = divmod(j, 6)
            owner = (token + k) % 7   # 让最后一路没有有效行
            local = (47, 0, 32)[k % 3]
            route[j] = owner * 48 + local
            peer = owner ^ rank
            route[48+j] = peer * 48 + local if peer < 4 else 255
            if peer < 4:
                route[84:132].view("<u8")[token*4+peer] |= np.uint64(1 << local)
            if owner == rank:
                route[36:48].view("<u8")[token] |= np.uint64(1 << local)
                rows.append((local, j))
        for i, (expert, slot) in enumerate(sorted(rows)):
            ref["ids"][slot] = i
            ref["tags"][i] = expert << 8
            ref["mid"][i] = slot
            ref["scale"][i] = 1.5
        record["candidate"] = ref
        frames[rank] = (np.array([9, 4, 1, 512], dtype="<i8"), words)
    return frames


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.frames = fixture()
        self.record = unpack(self.frames[1][1])

    def test_shapes_and_clean_pair(self):
        self.assertEqual(self.record["reference"]["q"].shape, (6, 5120))
        self.assertEqual(self.record["reference"]["mid"].shape, (36, 2304))
        self.assertEqual(self.record["reference"]["route"].shape, (136,))
        self.assertEqual(self.record["generation"].shape, (36,))
        self.assertEqual(differences(self.frames), [])

    def test_invalid_storage(self):
        words = self.frames[0][1]
        for invalid in (words[:-1], words.reshape(2, -1), words.view("<f4"), words[::-1]):
            with self.assertRaises(ValueError):
                unpack(invalid)

    def test_byte_order_count_and_signed_zero(self):
        side = self.record["candidate"]
        side["q"][0, 4] = -1
        side["q"][1, 5] = 10
        side["scale"][-1] = -0.0
        self.assertEqual(differences(self.frames), [
            Difference(1, "q", 2, 4, 255, 0),
            Difference(1, "scale", 1, 143, 128, 0),
        ])

    def test_bad_reference_or_padding(self):
        for name, index in (("route", 36), ("route", 48), ("route", 84), ("route", 132),
                            ("ids", 1), ("tags", -1), ("scale", -1), ("s", 0)):
            with self.subTest(name=name, index=index):
                field = self.record["reference"][name]
                old = field[index]
                field[index] += 1
                with self.assertRaises(ValueError):
                    differences(self.frames)
                field[index] = old

    def test_duplicate_selection(self):
        route = self.record["reference"]["route"]
        route[1] = route[0]
        with self.assertRaisesRegex(ValueError, "专家重复"):
            differences(self.frames)

    def test_group_epoch_and_header(self):
        self.record["generation"][2] += 1
        with self.assertRaisesRegex(ValueError, "代次"):
            differences(self.frames)
        self.frames[1][0][2] += 1
        with self.assertRaisesRegex(ValueError, "步号"):
            differences(self.frames)
        del self.frames[2]
        with self.assertRaisesRegex(ValueError, "rank"):
            differences(self.frames)
