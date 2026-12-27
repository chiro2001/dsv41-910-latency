"""Reuse the same W8 layout and Cube code as the separate-stream baseline."""

from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
src = root.parents[1] / "w4a8"
out = root / "build"
(out / "tpbuild").mkdir(parents=True, exist_ok=True)
env = dict(os.environ, QB8_SOURCE=str(root.parents[2] / "qkv/qb8.asc"))
subprocess.run([sys.executable, "-B", str(src / "sharegen.py")], cwd=out, env=env, check=True)
text = (out / "tpbuild/share.asc").read_text().split("template<int W,int D,int Chunk>\n__global__", 1)[0]
if text.count("namespace {") != 1 or "__global__" in text or "void vector(" not in text:
    raise RuntimeError("Unexpected share8 device template")
(out / "w8_mm.h").write_text("#pragma once\n" + text.replace("namespace {", "namespace w8_mm {"))
