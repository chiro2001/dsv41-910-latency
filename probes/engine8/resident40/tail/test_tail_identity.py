from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from tail_identity import verify_files


class TestIdentity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source"
        self.live = Path(temp.name) / "deployed"
        self.names = {k: k + ".py" for k in ("hook", "audit", "layout", "ipc")}
        self.names.update(entry="build/entry.so", ffn="build/ffn.so")
        self.pins = {k: sha256(k.encode()).hexdigest() for k in self.names}
        for root in (self.source, self.live):
            (root / "build").mkdir(parents=True)
            for role, name in self.names.items():
                (root / name).write_bytes(role.encode())

    def verify(self, mode="on", check_hook=None):
        return verify_files(self.source, self.live, self.names, self.pins, mode,
                            check_hook=check_hook)

    def test_modes(self):
        self.assertEqual(self.verify(), self.pins)
        for root in (self.source, self.live):
            (root / "hook.py").write_bytes(b"instrumented")
        hook = sha256(b"instrumented").hexdigest()
        self.assertEqual(self.verify("check", hook)["hook"], hook)
        with self.assertRaises(ValueError):
            self.verify("on", hook)
        with self.assertRaises(ValueError):
            self.verify()
        (self.live / "build/ffn.so").write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.verify("check", hook)

    def test_all_six(self):
        for root in (self.source, self.live):
            for role, name in self.names.items():
                (root / name).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    self.verify()
                (root / name).write_bytes(role.encode())
        self.pins.pop("layout")
        with self.assertRaises(ValueError):
            self.verify()

    def test_path(self):
        (self.live / "build").rename(self.live / "copy")
        (self.live / "build").symlink_to("copy")
        with self.assertRaises(ValueError):
            self.verify()
        self.names["hook"] = "../source/hook.py"
        with self.assertRaisesRegex(ValueError, "相对路径"):
            self.verify()
