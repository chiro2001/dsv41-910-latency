"""INT8 Q_A/KV fragment. L1 is filled by the surrounding Ascend C MIX kernel."""
from pathlib import Path
from ptodsl import pto


@pto.jit(target="a3", backend="emitc", mode="explicit", ast_rewrite=False)
def qkv_dot(a_offset: pto.i64, b_offset: pto.i64, first: pto.i32):
    with pto.section("cube"):
        a1 = pto.alloc_tile(shape=[16,640],dtype=pto.i8,memory_space="MAT",
                            blayout="ColMajor",slayout="RowMajor",addr=a_offset)
        b1 = pto.alloc_tile(shape=[640,96],dtype=pto.i8,memory_space="MAT",
                            blayout="RowMajor",slayout="ColMajor",addr=b_offset)
        a2 = pto.alloc_tile(shape=[16,640],dtype=pto.i8,memory_space="LEFT",
                            blayout="RowMajor",slayout="RowMajor",addr=0)
        b2 = pto.alloc_tile(shape=[640,96],dtype=pto.i8,memory_space="RIGHT",
                            blayout="RowMajor",slayout="ColMajor",addr=0)
        acc = pto.alloc_tile(shape=[16,96],dtype=pto.i32,memory_space="ACC",
                             blayout="ColMajor",slayout="RowMajor",fractal_size=1024,addr=0)
        pto.tile.mov(a1,a2)
        pto.tile.mov(b1,b2)
        pto.set_flag("MTE1","M",event_id=0)
        pto.wait_flag("MTE1","M",event_id=0)
        with pto.if_(first > 0) as branch:
            with branch.then_:
                pto.tile.matmul(a2,b2,acc)
            with branch.else_:
                pto.tile.matmul_acc(acc,a2,b2,acc)


if __name__ == '__main__':
    out = qkv_dot.compile()
    path = Path(out.native_library_path()).parent / 'kernel.cpp'
    src = path.read_text()
    assert 'TMATMUL(' in src and 'TMATMUL_ACC(' in src
    print(path)
