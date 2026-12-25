"""Generate an isolated MIX kernel from the project's own W4A8 implementations."""
from pathlib import Path
d=Path("build")
vector=(d/"a3_vector.asc").read_text().split('extern "C" void lx_pack_launch')[0]
assert vector.count('    TPipe pipe;')==2
vector=vector.replace('extern "C" __global__ __aicore__ void','__aicore__ inline void')
vector=vector.replace('    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);','')
vector=vector.replace('    TPipe pipe;','')
# Do not fetch the unused padded rows.
vector=vector.replace('    DataCopy(src, raw[2*row*n], 2*n);','')
vector=vector.replace('    if (eid >= experts) return;', '    if (eid >= experts) return;\n    DataCopy(src, raw[2*row*n], 2*n);')
cube=(d/"a3_stream.asc").read_text().split('}  // namespace')[0]+'}\n'
cube=cube.replace('        for (int i=0; i<2; ++i) {','    }\n    __aicore__ inline void flags() {\n        for (int i=0; i<2; ++i) {',1)
assert 'void product' in cube and 'void run' in cube
(d/'inline.asc').write_text(vector+cube+Path('inline.tail').read_text())
