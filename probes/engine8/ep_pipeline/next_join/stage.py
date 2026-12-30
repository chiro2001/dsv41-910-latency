"""在独立目录重建跨层规约和注意力源码。"""
from pathlib import Path
import argparse
import shutil
import tempfile
import subprocess

HERE = Path(__file__).resolve().parent


def move_qkv(folder):
    """三个连续面板各占 120 KiB，不覆写 mHC 的前两个 L1 面板。"""
    proj = folder/"projection.h"
    main = folder/"p8.asc"
    s = proj.read_text()
    a = s.index("    // The mHC input has arrived.")
    b = s.index("    LoadData(a,l1a,ld);", a)
    if s[a:b].count("load_part(qb,bid,") != 2:
        raise ValueError("QA/KV 预读位置变化")
    proj.write_text(s[:a]+s[b:])
    s = main.read_text()
    line = "if(id<G) load_part(b,id,0);"
    if s.count(line) != 1:
        raise ValueError("首片读取位置变化")
    main.write_text(s.replace(line, "if(id<G) {load_part(b,id,0);load_part(b,id,1);load_part(b,id,2);}"))


def stage(dest, early_qkv=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(HERE.parents[1]/"fast8/join", work/"join")
        subprocess.run(["git", "apply", "--whitespace=error", str(HERE/"join.patch")],
                       cwd=work, check=True)
        if early_qkv:
            move_qkv(work/"join")
        shutil.copytree(work, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--early-qkv", action="store_true", help="规约期间预读前三个 QA/KV 权重面板")
    stage(**vars(parser.parse_args()))
