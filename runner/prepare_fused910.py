"""Fixed one-row DSA target metadata. Learn the model's own destinations once."""
import torch
import triton
import triton.language as tl


@triton.jit
def _metadata(desc, seq, lens, half, rest, slots, pos, cu,
              block, ring, mask, src, ct, st, c, s,
              CS: tl.constexpr, SS: tl.constexpr, ROWS: tl.constexpr):
    # desc consists of 13 four-word slot entries, 5 pairs of plan addresses,
    # then 2 six-word rotary entries. Addresses belong to this rank only.
    lane = tl.program_id(0)
    length = tl.load(seq).to(tl.int32)
    if lane == 0:
        tl.store(lens, length)
        tl.store(half, length//2)
        tl.store(rest, length&1)
    if lane < 13:
        base = desc+lane*4
        off = tl.load(base)
        xy = tl.cast(tl.load(base+1), tl.pointer_type(tl.int32))
        flat = tl.cast(tl.load(base+2), tl.pointer_type(tl.int64))
        compress = tl.load(base+3)
        j = tl.arange(0,8)
        v = tl.load(slots+off+j,j<6,other=-1).to(tl.int32)
        p = tl.load(pos+j,j<6,other=0)
        valid = (v>=0)&((compress==0)|(((v&1)==1)&((p&1)==1)&(j<tl.load(cu+1))))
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
        rope_pos = tl.minimum(tl.maximum(0,tl.load(pos+rope_lane)),8191)
        rope_col = tl.arange(0,64)
        tl.store(y+rope_lane*64+rope_col,tl.load(a+rope_pos*tl.load(rope_base+4)+rope_col))
        tl.store(z+rope_lane*64+rope_col,tl.load(b+rope_pos*tl.load(rope_base+5)+rope_col))
    else:
        # All six compressor lanes read the live inputs, never the length
        # written by lane zero. No cross-core barrier is required.
        i = lane-30
        idx = tl.load(block).to(tl.int32)
        end = tl.load(cu+1).to(tl.int32)
        limit = tl.minimum(end,6)
        if i == 0:
            first = tl.load(cu).to(tl.int32)
            used = tl.where(idx>0,tl.maximum(0,limit-first),0)
            j = tl.arange(0,8)
            val = tl.where(j==0,tl.maximum(0,length-(end-first)),
                           tl.where(j==1,used,tl.where(j<4,first,tl.where(used>0,idx,0))))
            tl.store(ring+j,val,j<5)
            p = tl.load(pos+j,j<6,other=0)
            ok = ((p&1)!=0)&(j<limit)&(idx>0)
            tl.store(mask+j,ok,j<6)
            tl.store(src+j,tl.where(ok,p-1,0),j<6)
        now = tl.load(pos+i).to(tl.int32)
        valid = ((now&1)!=0)&(i<limit)&(idx>0)
        r = tl.where(valid&(now>=1)&(now<=ROWS),now-1,0)
        col = tl.arange(0,64)
        tl.store(c+i*64+col,tl.load(ct+r*CS+col))
        tl.store(s+i*64+col,tl.load(st+r*SS+col))


class Track:
    def __init__(self, fn, jobs):
        self.fn, self.jobs = fn, jobs

    def __getitem__(self, grid):
        launch = self.fn[grid]
        def run(*args):
            self.jobs.append(args)
            return launch(*args)
        return run


def record(call):
    import meta910, slot910, c2meta910
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder as Builder
    slots, plans, compressors, targets = [], [], [], []
    original = Builder._publish_task

    def publish(self, shared, key, buffer, stage, run):
        count = len(plans)
        output = original(self, shared, key, buffer, stage, run)
        if count != len(plans):
            targets.append(buffer)
        return output

    hooks = [(slot910,'_slot_pair',slots), (meta910,'_plan_lookup',plans),
             (c2meta910,'_c2_fast',compressors)]
    Builder._publish_task = publish
    restore = []
    try:
        for obj, name, jobs in hooks:
            fn = getattr(obj, name)
            restore.append((obj, name, fn))
            setattr(obj, name, Track(fn, jobs))
        out = call()
    finally:
        Builder._publish_task = original
        for obj, name, fn in restore:
            setattr(obj, name, fn)
    if tuple(map(len,(slots,plans,compressors,targets))) != (13,5,1,5):
        raise RuntimeError('Unexpected T6 builder counts')
    return out, slots, plans, compressors[0], targets


class Fused:
    def __init__(self, b, tables, mappings, call):
        from vllm_ascend.ops.rope_dsv4 import _ROPE_STATE
        out, jobs, plans, compressor, targets = record(call)
        self.out = out
        ptr = []
        for job in jobs:
            x, pos, cu, xy, flat, n, page, ss, ys, ps, valid, nr, c2, use_pos = job
            offset = (x.data_ptr()-mappings.data_ptr())//mappings.element_size()
            if (not (0 <= offset <= (mappings.shape[0]-1)*mappings.stride(0))
                    or offset % mappings.stride(0) or x.dtype!=mappings.dtype
                    or n!=6 or valid!=6 or nr!=1 or ss!=1 or ys!=2 or page!=(64 if c2 else 128)
                    or xy.dtype!=torch.int32 or flat.dtype!=torch.int64 or not xy.is_contiguous()
                    or not flat.is_contiguous() or xy.shape!=(6,2) or flat.shape!=(6,)
                    or (c2 and (not use_pos or ps!=1 or pos.data_ptr()!=b.positions.data_ptr()))):
                raise RuntimeError(('Invalid T6 DSA slot',offset,n,page,ss,ys,ps,c2,use_pos))
            ptr.extend((offset,xy.data_ptr(),flat.data_ptr(),int(c2)))
        self.hold = []
        for plan, dst in zip(plans,targets):
            table = plan[0]
            if (table.shape!=(8193,1024) or table.dtype!=torch.int32 or dst.dtype!=torch.int32
                    or not table.is_contiguous() or not dst.is_contiguous() or dst.numel()!=1024):
                raise RuntimeError(('Invalid T6 plan',table.shape,dst.shape))
            ptr.extend((table.data_ptr(),dst.data_ptr()))
            self.hold.extend((table,dst))
        proxy = next(x.cos for x in out.values() if getattr(x,'cos',None) is not None)
        for key, groups in proxy._data.items():
            if 'default' not in groups:
                continue
            a,d = _ROPE_STATE.full_rope_cache[key]
            y,z = groups['default']
            if (a.size(0)<8192 or d.size(0)<8192 or y.size(0)!=6 or z.size(0)!=6
                    or not all(x.dtype==torch.float32 and x.shape[1:]==(1,1,64)
                               and x.stride(-1)==1 for x in (a,d,y,z))
                    or not y.is_contiguous() or not z.is_contiguous()):
                raise RuntimeError('Invalid T6 rotary cache')
            ptr.extend((a.data_ptr(),d.data_ptr(),y.data_ptr(),z.data_ptr(),a.stride(0),d.stride(0)))
            self.hold.extend((a,d,y,z))
        if len(ptr)!=74:
            raise RuntimeError(('Invalid T6 rotary count',len(ptr)))
        meta = next(x for x in out.values() if getattr(x,'cmp_residual',None) is not None)
        lengths = (meta.seq_lens,meta.cache_seq_lens,meta.cmp_residual)
        cu, lens, block, pos, ring, mask, src, ct, st, c, s, n, valid, cs, ss, rows = compressor
        if (n!=6 or valid!=6 or cs==0 or pos.data_ptr()!=b.positions.data_ptr()
                or cu.data_ptr()!=b.query_start_loc.data_ptr()
                or lens.data_ptr()!=meta.seq_lens.data_ptr()
                or block.data_ptr() not in {x.data_ptr() for x in tables}):
            raise RuntimeError(('Invalid T6 compressor',n,valid,cs,pos.data_ptr()==b.positions.data_ptr(),
                                cu.data_ptr()==b.query_start_loc.data_ptr(),lens.data_ptr()==meta.seq_lens.data_ptr(),
                                block.data_ptr() in {x.data_ptr() for x in tables}))
        desc = torch.tensor(ptr, device=b.input_ids.device,dtype=torch.int64)
        self.args = (desc,b.seq_lens,*lengths,mappings,b.positions,b.query_start_loc,
                     block,ring,mask,src,ct,st,c,s,cs,ss,rows)

    def replay(self):
        _metadata[(36,)](*self.args)
