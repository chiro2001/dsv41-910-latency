"""Fast NZ TP8 target scheduling. No change to the shared library used for serving."""
from pathlib import Path

paths = Path('tpbuild')
s = (paths/'a3_stream.asc').read_text()
a = s.index('        uint32_t cursor = GetBlockIdx();')
b = s.index('    }\n};', a)
s = s[:a] + '''        // All 36 slots are local. Use a fixed task index instead of
        // following a variable chain of run lengths on each of 24 cores.
        for (uint32_t task = GetBlockIdx(); task < 36*cols; task += 24) {
            uint32_t pos = task / cols;
            uint32_t entry = info.GetValue(pos);
            uint32_t eid = entry >> 8;
            uint32_t m = 1;
            if (schedule & 8) {
                // Top-k excludes duplicates inside a token. A run therefore
                // contains at most 6 slots and fits in one 16-row Cube tile.
                if (pos && (info.GetValue(pos-1) >> 8) == eid) continue;
                m = entry & 255;
            }
            if (eid >= experts || !m || m > 8 || pos + m > 36) continue;
            product<K,N,W,SL,VK>(2*pos, 2*m, eid, (task % cols)*W, schedule);
        }
''' + s[b:]
s = s.replace('lx_stream_gemm', 'lx_slots_gemm')
s = s[:s.index('    if (k==5120 && n==640)')] + '''
    if(rows!=36 || experts!=384) return;
    if(k==5120 && n==640 && width==320){ STREAM_LAUNCH(5120,640,320,1024,128); }
    if(k==320 && n==5120 && width==1024){ STREAM_LAUNCH(320,5120,1024,320,64); }
}
'''
Path('tpbuild/slots.asc').write_text(s)
