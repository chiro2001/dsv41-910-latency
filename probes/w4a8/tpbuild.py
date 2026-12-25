"""Derive the A3 streaming kernels for TP8 logical 288 -> physical 320.
Build under its own directory. Use the previous probe's sorted pack ABI."""
from pathlib import Path
import shutil
src=Path("build")
dst=Path("tpbuild")
dst.mkdir(exist_ok=True)
for name in ["a3_nibbles.h","a3_cube.asc","a3_vector.asc","a3_build.sh","a3_stream_build.sh"]:
    shutil.copy(src/name,dst/name)
s=(src/'a3_sparse_binding.cpp').read_text()
assert 'n == 2304 || n == 4608 || down' in s
s=s.replace('n == 2304 || n == 4608 || down','n == 640 || down')
(dst/'a3_sparse_binding.cpp').write_text(s)
s=(src/'a3_stream_binding.cpp').read_text()
s=s.replace('k == 1152 || k == 2304','k == 320')
s=s[:s.index('    TORCH_CHECK((k == 5120')] + """    TORCH_CHECK((k == 5120 && n == 640 && (tile==64 || tile==128 || tile==320 || tile==640)) ||
                (k == 320 && n == 5120 && (tile==256 || tile==320 || tile==512 || tile==640 || tile==1024)),
                "Unsupported TP8 A3 GEMM");
""" + s[s.index('    check(q, q.device()'):]
(dst/'a3_stream_binding.cpp').write_text(s)
s=(src/'a3_stream.asc').read_text()
s=s[:s.index('    if (k==5120 && n==4608)')]
for k,n,tiles in [(5120,640,[(64,5120,1024),(128,2560,512),(320,1024,128),(640,512,64)]),
                  (320,5120,[(256,320,64),(320,320,64),(512,320,64),(640,320,64),(1024,320,64)])]:
    s+='    if (k==%d && n==%d) {\n'%(k,n)
    for tile,sl,vk in tiles:
        s+='        if (width==%d) { STREAM_LAUNCH(%d,%d,%d,%d,%d); }\n'%(tile,k,n,tile,sl,vk)
    s+='    }\n'
(dst/'a3_stream.asc').write_text(s+'}\n')
