"""检查独立构建目录和相邻通信区的边界。"""
from pathlib import Path
import tempfile
import unittest

from reduce_gate.stage import stage


class ReduceGate(unittest.TestCase):
    def test_build_tree(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)/"out"
            stage(work)
            kernel = (work/"gate/gate.asc").read_text()
            self.assertIn("route165::fan<30>", kernel)
            self.assertIn("gate_read<1024,H-1024>", kernel)
            self.assertIn("post_collapse<false, true, true>", kernel)
            self.assertIn("if constexpr(!IN_UB)", (work/"mhc/exact/build/stages.h").read_text())
            self.assertIn("TORCH_LIBRARY(gate165_2,", (work/"gate/binding.cpp").read_text())
            self.assertIn("LX_FAST8_GRAPH", (work/"gate/transfer.h").read_text())
            with self.assertRaises(FileExistsError):
                stage(work)

    def test_bank_layout(self):
        slab, lane = 65536, 128
        bank = 2*slab+2048
        self.assertEqual(2*bank, 266240)
        self.assertLessEqual(524288+bank+slab+24*lane, 786432)
        for parity in (0, 1):
            start = 786432+parity*bank
            self.assertLessEqual(6*5120*2, slab)
            self.assertLessEqual(start+slab+30*lane, min(start+bank, 1048576))
        self.assertLessEqual(2*bank+(48+30)*lane, 1048576)


if __name__ == "__main__":
    unittest.main()
