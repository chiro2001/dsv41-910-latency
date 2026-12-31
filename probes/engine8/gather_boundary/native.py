"""仅供本目录内的合成输入探针使用。"""
import ctypes as C
from pathlib import Path


PTR = C.c_void_p
INT = C.c_int
DEFAULT = Path(__file__).resolve().parent / "build"


def launch(build, symbol, signature, *args):
    library = C.CDLL(str((build / f"lib{symbol}.so").resolve()))
    fn = getattr(library, symbol)
    fn.argtypes = signature
    fn.restype = None

    def call(stream):
        fn(stream, *args)

    return call


def producer(build, n, layout, src, result):
    """src 依次为 W2、bias、scale、索引、可选 tags、权重和共享专家输出。"""
    if n not in (5, 6):
        raise ValueError(n)
    if layout == "ep" and len(src) == 7:
        e = 48 if n == 6 else 16
        return launch(build, "ep8_sum", [PTR]*8 + [INT, INT, PTR],
                      *src[:-1], result, e, 4, src[-1])
    if layout == "tp" and len(src) == 6:
        symbol = "nz8_sum_fused" if n == 6 else "nz5_sum_fused"
        return launch(build, symbol, [PTR]*8, *src[:-1], result, src[-1])
    raise ValueError((layout, len(src)))


def consumer(build, n, world, buffers):
    """world=1 使用外部归约后的 roll_piece，2/8 使用按 rank 排列的数据。"""
    if n not in (5, 6) or world not in (1, 2, 8) or len(buffers) != 21:
        raise ValueError((n, world, len(buffers)))
    symbol = "roll_piece" if world == 1 else f"gather_roll{world}"
    ptrs = (PTR * 21)(*(buffers[i] for i in range(21)))
    return launch(build, symbol, [PTR, INT, INT, INT, C.POINTER(PTR)], n, 1, 7, ptrs)
