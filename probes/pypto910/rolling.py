"""Compile-only A2/A3 probe for two Cube steps with a concurrent Vector tail.

No host launch is provided. The FFTS argument must be a runtime-supplied
synchronization address, not a tensor. One MIX block only, rounds in {1, 2}. This is a protocol
and code generation check, not a complete decoder layer or timing harness.
"""
import os
from pathlib import Path
from ptodsl import pto
from ptodsl._surface_values import unwrap_surface_value
from ptoas.mlir.dialects import pto as ir_pto


def part(view, row, rows, width):
    return pto.partition_view(view, offsets=[row, 0], sizes=[rows, width])


def operand(space, rows, right=False):
    return pto.alloc_tile(
        shape=[rows, 64], dtype=pto.i8, memory_space=space,
        blayout="RowMajor" if right else "ColMajor",
        slayout="ColMajor" if right else "RowMajor",
        addr=4096 if right and space == "MAT" else 0,
    )


def dot_steps(x, w, tmp, rounds):
    x_view = pto.make_tensor_view(x, shape=[32, 64], strides=[64, 1])
    w_view = pto.make_tensor_view(w, shape=[64, 128], strides=[1, 64], layout="DN")
    t_view = pto.make_tensor_view(tmp, shape=[32, 64], strides=[64, 1])
    x1 = operand("MAT", 16)
    w1 = operand("MAT", 64, True)
    a = operand("LEFT", 16)
    b = operand("RIGHT", 64, True)
    c = pto.alloc_tile(shape=[16, 64], dtype=pto.i32, memory_space="ACC",
                       blayout="ColMajor", slayout="RowMajor", fractal_size=1024, addr=0)
    pto.tile.load(pto.partition_view(w_view, offsets=[0, 0], sizes=[64, 64]), w1)
    with pto.for_(pto.const(0), pto.cast(rounds, pto.index), step=pto.const(1)) as i:
        pto.tile.load(part(x_view, i * 16, 16, 64), x1)
        pto.pipe_barrier("ALL")
        pto.tile.mov(x1, a)
        pto.tile.mov(w1, b)
        pto.pipe_barrier("ALL")
        pto.tile.matmul(a, b, c)
        pto.pipe_barrier("ALL")
        pto.tile.store(c, part(t_view, i * 16, 16, 64))
        pto.syncall(mode="hard", core_type="mix")
        with pto.if_(i + 1 < pto.cast(rounds, pto.index)) as branch:
            with branch.then_:
                pto.tile.load(pto.partition_view(w_view, offsets=[0, (i + 1) * 64], sizes=[64, 64]), w1)
        pto.syncall(mode="hard", core_type="mix")


def vector_tail(tmp, y, rounds):
    t_view = pto.make_tensor_view(tmp, shape=[32, 64], strides=[64, 1])
    y_view = pto.make_tensor_view(y, shape=[32, 64], strides=[64, 1])
    v = pto.alloc_tile(shape=[8, 64], dtype=pto.i32, addr=0)
    out = pto.alloc_tile(shape=[8, 64], dtype=pto.i32, addr=4096)
    lane = pto.cast(pto.get_subblock_idx(), pto.index)
    with pto.for_(pto.const(0), pto.cast(rounds, pto.index), step=pto.const(1)) as i:
        row = i * 16 + lane * 8
        pto.syncall(mode="hard", core_type="mix")
        pto.tile.load(part(t_view, row, 8, 64), v)
        pto.pipe_barrier("ALL")
        pto.tile.add(v, v, out)
        pto.pipe_barrier("ALL")
        pto.tile.store(out, part(y_view, row, 8, 64))
        pto.syncall(mode="hard", core_type="mix")


@pto.jit(target=os.environ.get("PTO_TARGET", "a3"), backend="emitc", mode="explicit", sched_mode=1, ast_rewrite=False)
def rolling_step(ffts: pto.ptr(pto.i64, "gm"), x: pto.ptr(pto.i8, "gm"),
             w: pto.ptr(pto.i8, "gm"), tmp: pto.ptr(pto.i32, "gm"),
             y: pto.ptr(pto.i32, "gm"), rounds: pto.i32):
    ir_pto.set_ffts(unwrap_surface_value(ffts))
    with pto.section("cube"):
        dot_steps(x, w, tmp, rounds)
    with pto.section("vector"):
        vector_tail(tmp, y, rounds)


if __name__ == "__main__":
    mod = rolling_step.compile()
    Path("rolling_step.pto").write_text(mod.mlir_text())
    print("PTO IR OK", flush=True)
    print(mod.native_library_path())
