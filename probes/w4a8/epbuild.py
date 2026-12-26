"""Isolated EP4 / EP8 dispatch and merge. Run prepare.py first for the EP8 stream."""
from pathlib import Path
from shutil import copyfile

src = Path('../../moe')
dest = Path('epbuild')
dest.mkdir(exist_ok=True)
for f in ('a3_build.sh', 'a3_stream_build.sh', 'a3_nibbles.h', 'a3_cube.asc',
          'a3_sparse_binding.cpp', 'a3_stream_binding.cpp', 'a3_stream.asc'):
    copyfile(src / f, dest / f)

binding = (src / 'a3_binding.cpp').read_text()
(dest / 'a3_binding.cpp').write_text(binding.replace('lx_a3_moe','lx_ep_rank'))
s = (src / 'a3_kernels.asc').read_text()
anchor = '        write_prefix(idx[r], row, 1);\n        return;'
assert s.count(anchor) == 1
# Live pairs fill the sorted prefix, remote pairs write the invalid suffix in
# reverse source order. This prevents stale tags surviving across graph replays.
s = s.replace(anchor, '''        write_prefix(idx[r], row, 1);
        if constexpr (Split) {
            uint32_t before = 0;
            for (uint32_t j = 0; j < r; ++j)
                before += static_cast<uint32_t>(static_cast<uint32_t>(labels.GetValue(j)) - first >= count);
            GlobalTensor<uint32_t> info;
            info.SetGlobalBuffer((__gm__ uint32_t*)groups_addr, N);
            write_prefix(info[N-1-before], row.ReinterpretCast<uint32_t>(), 1);
        }
        return;''')
(dest / 'a3_kernels.asc').write_text(s)
s = (src / 'a3_vector.asc').read_text()
read = '    DataCopy(src, raw[2*row*n], 2*n);\n'
skip = '    if (eid >= experts) return;\n'
assert s.count(read) == s.count(skip) == 1
(dest / 'a3_vector.asc').write_text(s.replace(read, '').replace(skip, skip+read))
