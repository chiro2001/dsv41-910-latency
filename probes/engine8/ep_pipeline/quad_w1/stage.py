"""在独立临时目录应用 W1 增量，保留原有部署入口。"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
ROOT = ENGINE.parents[1]


def stage(dest):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "gate").mkdir()
        sources = ("up.asc", "act.asc")
        (work / "pair.asc").write_bytes(b"".join((ENGINE / "ep_bitmap" / name).read_bytes()
                                                  for name in sources))
        for name in ("gate/gate.asc", "gate/binding.cpp", "peer.py"):
            shutil.copyfile(ENGINE / "fast8" / name, work / name)
        shutil.copyfile(ROOT / "runner" / "trace910.py", work / "trace910.py")
        for name in ("entry.cpp", "quad_hook.py"):
            shutil.copyfile(HERE / name, work / name)
        subprocess.run(["git", "apply", "--whitespace=error", str(HERE / "quad.patch")],
                       cwd=work, check=True)
        for f in work.glob("*.py"):
            compile(f.read_text(), f.name, "exec")
        shutil.copytree(work, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
