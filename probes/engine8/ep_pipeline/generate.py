"""Generate the standalone EP8 wave experiment using the deployed W1/Act/W2 code."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BITMAP = HERE.parent / "ep_bitmap"
_paths = sys.path[:]
try:
    sys.path.insert(0, str(HERE.parent / "ep_prefetch"))
    from emit import source as down_source
finally:
    sys.path[:] = _paths


def once(s, before, after, n=1):
    if s.count(before) != n:
        raise ValueError(f"Expected {n} occurrences of {before!r}")
    return s.replace(before, after)


def generate(grid=20):
    if grid not in (20, 24):
        raise ValueError(grid)
    up = (BITMAP / "up.asc").read_text()
    act = (BITMAP / "act.asc").read_text()
    # W2 always uses 20 AIC. W1 uses 18 or 24 depending on the MIX grid.
    i = up.index("        uint32_t cursor = GetBlockIdx();")
    j = up.index("\n};", i)
    wave = once(up[i:j], "GetBlockNum()", "18u" if grid == 20 else "24u", 2)
    if grid == 24:
        wave = once(wave, "if constexpr(W==256)", "if constexpr(W==192)")
    up = up[:j] + """
    template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK, uint32_t Mode>
    __aicore__ inline void wave(uint64_t active) {
        constexpr uint32_t cols=N/W, schedule=0;
""" + wave + up[j:]
    vec = act[act.index("__global__ __aicore__ void lx_e15_pack"):act.index('extern "C" void a15')]
    vec = once(vec, "__global__ __aicore__ void lx_e15_pack", "__aicore__ inline void pack_row")
    vec = once(vec, "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);", "")
    w2 = down_source("stagger").split("#define STREAM_LAUNCH")[0]
    w2 = once(w2, "namespace {", "namespace down {")
    w2 = once(w2, "}  // namespace\n", "")
    w2 = once(w2, "GetBlockIdx()/6", "GetBlockIdx()/3")
    schedule = (HERE / "waves.h").read_text()
    if grid == 24:
        # Keep the separate-launch control identical. Only change the MIX kernel.
        schedule = once(schedule, "GetBlockIdx()<18", "GetBlockIdx()<24", 2)
        schedule = once(schedule, "d.wave<5120,4608,256", "d.wave<5120,4608,192", 2)
        schedule = once(schedule, "<<<20,nullptr,stream>>>(x,labels", "<<<24,nullptr,stream>>>(x,labels", 5)
        schedule = once(schedule, "const uint64_t* masks)", "const uint64_t* masks, uint64_t ahead=0)")
        schedule = once(schedule, " : 0xffffffffu;", " : (ahead ? __builtin_ctzll(ahead) : 0xffffffffu);")
        for group in ("early", "rest", "mask"):
            extra = ",rest" if group == "early" else ""
            schedule = once(schedule, f"project_rows(proj,row,{group},masks);",
                            f"if(GetBlockIdx()<20) project_rows(proj,row,{group},masks{extra});")
    return "\n".join([up, act, vec, w2, "}", schedule])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--grid", type=int, choices=(20, 24), default=20)
    parser.add_argument("--ticks", action="store_true")
    args = parser.parse_args()
    code = generate(args.grid)
    if args.ticks:
        from instrument import instrument
        code = instrument(code, args.grid)
    args.out.write_text(code)
