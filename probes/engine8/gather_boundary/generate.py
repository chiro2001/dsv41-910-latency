"""独立生成 AllGather 之后的 mHC + Q_A/KV 探针，保留常规构建。"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]

LOAD = """// X 按 [rank, token, 5120] 排列。按 32 字节为单位跨 rank 取同一片。
    static_assert(!NORMALIZE && STORE_XF && H == 5120 && D == 1024);
    constexpr int P = GATHER_RANKS;
    static_assert(P == 2 || P == 8);
    auto parts = ub<B>(96*1024,P*D);
    auto partial = ub<float>(112*1024,P*D);
    DataCopy(parts,gm<B>(X)[xo],
        DataCopyParams{P,D/16,static_cast<uint16_t>((tokens*H-D)/16),0});"""

REDUCE = """// 与 ranksum910.combine 保持相同的 FP32 累加顺序和 BF16 舍入点。
    Cast(partial,parts,RoundMode::CAST_NONE,P*D);
    Cast(xf[D],raw[D],RoundMode::CAST_NONE,4*D);
    vbar();
    Add(xf,partial,partial[D],D);
    #pragma unroll
    for(int i=2;i<P;++i) {
        vbar();
        Add(xf,xf,partial[i*D],D);
    }
    vbar();
    Cast(raw,xf,RoundMode::CAST_RINT,D);
    vbar();
    Cast(xf,raw,RoundMode::CAST_NONE,D);"""


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"基准源代码已变化，预期唯一片段 {before!r}")
    return text.replace(before, after)


def variant(stages, roll, world):
    if world not in (2, 8):
        raise ValueError(world)
    stages = once(stages, "int block=GetBlockIdx())", "int block,int tokens)")
    stages = once(stages, "DataCopy(raw,gm<B>(X)[xo],D);", LOAD)
    stages = once(stages, "Cast(xf,raw,RoundMode::CAST_NONE,(NORMALIZE ? 6 : 5)*D);", REDUCE)
    roll = once(roll, "NE,ix);", "NE,ix,n);")
    for prefix in ("lx_", ""):
        symbol = f"{prefix}roll_piece"
        roll = once(roll, f"void {symbol}(", f"void {prefix}gather_roll{world}(")
    roll = once(roll, "lx_roll_piece<<<", f"lx_gather_roll{world}<<<")
    return f"#define GATHER_RANKS {world}\n" + stages, roll


def generate(destination):
    destination = destination.resolve()
    # 复用原生成器，只在实验构建目录写入文件。
    for path in ("mhc/csrc/mhc910.asc", "mhc/exact/prepare.py", "probes/w4a8/mix.asc",
                 "moe/a3_vector.asc", "moe/a3_stream.asc", "probes/w4a8/flatend.asc",
                 "probes/w4a8/token_down.asc", "probes/w4a8/nz8gen.py", "probes/w4a8/nz5gen.py"):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    subprocess.run([sys.executable, "-B", "mhc/exact/prepare.py"], cwd=destination, check=True)
    work = destination / "probes/w4a8"
    for script in ("rollgen.py", "p1vec.py", "nz8gen.py", "nz5gen.py"):
        source = (work if script.startswith("nz") else ROOT / "probes/w4a8") / script
        subprocess.run([sys.executable, "-B", source], cwd=work, check=True)
    stages = (destination / "mhc/exact/build/stages.h").read_text()
    roll = (work / "roll_piece.asc").read_text()
    for world in (2, 8):
        path = destination / f"rank{world}"
        path.mkdir(exist_ok=True)
        header, source = variant(stages, roll, world)
        (path / "stages.h").write_text(header)
        (path / "gather_roll.asc").write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
