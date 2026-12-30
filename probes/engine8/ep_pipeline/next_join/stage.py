"""在独立目录重建跨层规约和注意力源码。"""
from pathlib import Path
import argparse
import shutil
import tempfile
import subprocess

HERE = Path(__file__).resolve().parent


def stage(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(HERE.parents[1]/"fast8/join", work/"join")
        subprocess.run(["git", "apply", "--whitespace=error", str(HERE/"join.patch")],
                       cwd=work, check=True)
        shutil.copytree(work, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
