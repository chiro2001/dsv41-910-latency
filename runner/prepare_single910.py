"""One launch for T6 row inputs, the live page table and DSA destinations."""
import torch
from prepare_joined910 import Joined
from prepare_input910 import _input6
import triton
import triton.language as tl


@triton.jit
def _one(desc, seq, lens, half, rest, slots, pos, cu,
              block, ring, mask, src, ct, st, c, s,
              CS: tl.constexpr, SS: tl.constexpr, ROWS: tl.constexpr,
              done, history, sample, draft, ids, padding, starts, lookback,
              counts, tabs, dsts, reach, enabled, GROUP: tl.constexpr, WIDTH: tl.constexpr):
    # desc consists of 13 four-word slot entries, 5 pairs of plan addresses,
    # then 2 six-word rotary entries. Addresses belong to this rank only.
    lane = tl.program_id(0)
    done0 = tl.load(done).to(tl.int32)
    length = done0+6
    if lane == 0:
        tl.store(lens, length)
        tl.store(half, length//2)
        tl.store(rest, length&1)
    if lane < 13:
        # Never read a buffer written by another program. Gather the
        # original control row, publish raw slots and evaluate the actual
        # attention group's slot from its own source table.
        ctrl = tl.cast(tl.load(tabs+lane),tl.pointer_type(tl.int32))
        pub = tl.cast(tl.load(dsts+lane),tl.pointer_type(tl.int32))
        count = tl.load(counts+lane)
        win = tl.load(reach+lane)
        size = tl.where(lane==1,32,128)
        low = tl.where(win>0,tl.maximum(0,done0-win)//size,0)
        cols = tl.arange(0,64)
        blocks = tl.load(ctrl+cols,(cols<count)&(cols>=low),other=0)
        tl.store(pub+cols,blocks,cols<count)
        t6 = tl.arange(0,8)
        pp = done0+t6
        seen = tl.load(enabled+lane)
        live = tl.load(ctrl+pp//128,seen&(t6<6),other=0)
        tl.store(slots+lane*2048+t6,tl.where(seen,live*128+(pp&127),-1),t6<6)
        tail = tl.arange(0,2048)
        tl.store(slots+lane*2048+tail,-1,tail>=6)
        base = desc+lane*4
        off = tl.load(base)
        xy = tl.cast(tl.load(base+1), tl.pointer_type(tl.int32))
        flat = tl.cast(tl.load(base+2), tl.pointer_type(tl.int64))
        compress = tl.load(base+3)
        j = tl.arange(0,8)
        group = (off//2048).to(tl.int32)
        gtab = tl.cast(tl.load(tabs+group),tl.pointer_type(tl.int32))
        keep = tl.load(enabled+group)
        gid = tl.load(gtab+pp//128,keep&(j<6),other=0)
        v = tl.where(keep,gid*128+(pp&127),-1)
        p = done0+j
        valid = (v>=0)&((compress==0)|(((v&1)==1)&((p&1)==1)&(j<6)))
        index = tl.where(compress==1, v//2, v)
        page = tl.where(compress==1, 64, 128)
        tl.store(xy+j*2,tl.where(valid,index//page,-1),j<6)
        tl.store(xy+j*2+1,tl.where(valid,index%page,-1),j<6)
        tl.store(flat+j,tl.where(valid,index,-1).to(tl.int64),j<6)
    elif lane < 18:
        plan_base = desc+52+(lane-13)*2
        table = tl.cast(tl.load(plan_base),tl.pointer_type(tl.int32))
        out = tl.cast(tl.load(plan_base+1),tl.pointer_type(tl.int32))
        plan_col = tl.arange(0,1024)
        row = tl.minimum(8192,tl.maximum(0,length))
        tl.store(out+plan_col,tl.load(table+row*1024+plan_col))
    elif lane < 30:
        rope_base = desc+62+((lane-18)//6)*6
        rope_lane = (lane-18)%6
        a = tl.cast(tl.load(rope_base),tl.pointer_type(tl.float32))
        b = tl.cast(tl.load(rope_base+1),tl.pointer_type(tl.float32))
        y = tl.cast(tl.load(rope_base+2),tl.pointer_type(tl.float32))
        z = tl.cast(tl.load(rope_base+3),tl.pointer_type(tl.float32))
        rope_pos = tl.minimum(tl.maximum(0,done0+rope_lane),8191)
        rope_col = tl.arange(0,64)
        tl.store(y+rope_lane*64+rope_col,tl.load(a+rope_pos*tl.load(rope_base+4)+rope_col))
        tl.store(z+rope_lane*64+rope_col,tl.load(b+rope_pos*tl.load(rope_base+5)+rope_col))
    elif lane < 36:
        # All six compressor lanes read the live inputs, never the length
        # written by lane zero. No cross-core barrier is required.
        i = lane-30
        btab = tl.cast(tl.load(tabs+GROUP),tl.pointer_type(tl.int32))
        sw = tl.load(reach+GROUP)
        limit0 = tl.where(GROUP==1,32,128)
        n0 = tl.load(counts+GROUP)
        active0 = (sw<=0)|(done0<sw+limit0)
        idx = tl.load(btab,mask=(n0>0)&active0,other=0)
        end = 6
        limit = tl.minimum(end,6)
        if i == 0:
            first = 0
            used = tl.where(idx>0,tl.maximum(0,limit-first),0)
            j = tl.arange(0,8)
            val = tl.where(j==0,tl.maximum(0,length-(end-first)),
                           tl.where(j==1,used,tl.where(j<4,first,tl.where(used>0,idx,0))))
            tl.store(ring+j,val,j<5)
            p = done0+j
            ok = ((p&1)!=0)&(j<limit)&(idx>0)
            tl.store(mask+j,ok,j<6)
            tl.store(src+j,tl.where(ok,p-1,0),j<6)
        now = done0+i
        valid = ((now&1)!=0)&(i<limit)&(idx>0)
        r = tl.where(valid&(now>=1)&(now<=ROWS),now-1,0)
        col = tl.arange(0,64)
        tl.store(c+i*64+col,tl.load(ct+r*CS+col))
        tl.store(s+i*64+col,tl.load(st+r*SS+col))
    else:
        _input6(done, history, sample, draft, ids, pos, seq, padding, starts, lookback, WIDTH)


class Single(Joined):
    captures_graph = False

    def __init__(self, r, batch):
        super().__init__(r, batch)
        t = self.table
        if (t.block_sizes != [128,32]+[128]*11 or t._slot_mapping_enabled[1]
                or t.slot_mappings.shape != (13,2048) or t.slot_mappings.dtype != torch.int32
                or not t.slot_mappings.is_contiguous()
                or any(x.ndim != 2 or x.shape[0] != 1 or x.shape[1] > 64
                       or x.dtype != torch.int32 or x.stride(1) != 1 for x in t.input_block_tables)):
            raise RuntimeError('Unexpected T6 page layout')
        self.binding = None
        batch.stats['single'] = 0

    def run(self, b, verifying=False):
        if self.pending is not None or verifying != self.batch.check or self.batch.graph is None:
            raise RuntimeError('Invalid T6 single-launch state')
        inputs, tensors = self.args(b)
        raw = self.batch.graph.args
        t = self.table
        counts = t.num_blocks.gpu
        # Read the live buffer directly, never the first count pointer.
        if counts.shape != (13,1) or counts.stride(0) != 1 or counts.dtype != torch.int32:
            raise RuntimeError('Unexpected T6 block counts')
        sig = tuple(x.data_ptr() for x in tensors)
        if self.binding is None:
            if not verifying:
                raise RuntimeError('No T6 single-launch audit')
            group = next(i for i,x in enumerate(t.input_block_tables)
                         if x.data_ptr() == raw[8].data_ptr())
            self.binding = (group, sig, tensors,
                            (tuple(t.input_block_tables), t._get_slot_mapping_view(6)))
            print("T6_SINGLE", group, t.block_sizes, flush=True)
        group, saved, _, tables = self.binding
        if sig != saved or t.num_blocks.np[group,0] < 1:
            raise RuntimeError('Changed T6 inputs or missing compressor page')
        done, history, sample, draft, ids, pos, seq, padding, cu, lookback = inputs
        _one[(37,)](*raw, done, history, sample, draft, ids, padding, cu, lookback,
                    counts, t.block_table_ptrs, t.input_block_table_ptrs,
                    t.sliding_window_reach, t.slot_mapping_enabled, group, cu.numel())
        self.batch.stats['single'] += 1
        if not verifying:
            self.batch.stats['replays'] += 1
            self.pending = b, tables
        return tables
