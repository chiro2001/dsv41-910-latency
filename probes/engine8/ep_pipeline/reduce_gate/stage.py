"""从四路 W1 和 mHC 构建源生成 T6 通信门控，在独立目录内应用增量。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
ROOT = ENGINE.parents[1]


def stage(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        subprocess.run([sys.executable, "-B", str(HERE.parent/"quad_w1/stage.py"),
                        str(base/"quad")], check=True)
        work = base/"work"
        work.mkdir()
        shutil.copytree(base/"quad/gate", work/"gate")
        for name in ("mhc/csrc/mhc910.asc", "mhc/exact/prepare.py"):
            target = work/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, target)
        subprocess.run([sys.executable, "-B", "mhc/exact/prepare.py"], cwd=work, check=True)
        shutil.copyfile(ENGINE/"comm8_fanout/transfer.h", work/"gate/transfer.h")
        subprocess.run(["git", "apply", "--whitespace=error", str(HERE/"gate.patch")],
                       cwd=work, check=True)
        shutil.copytree(work, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
