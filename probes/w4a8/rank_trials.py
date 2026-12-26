"""Block-interleaved rank graph timing, optionally with two EP8 owners."""
import torch,random,statistics as st,json
import torch.distributed as dist

def measure(args,stages,stream,inputs,banks,packed):
    count=args.count
    ep=args.ep
    methods=dict(direct=('direct',320,512,2,4),jpace=('jpace',320,512,2,4),
                 ahead=('direct',320,512,0,0),split=('direct',128,512,2,4),
                 rotate=('direct',320,512,4,4),wide=('direct',320,1024,2,4),
                 interleave=('interleave',320,512,2,4),tail=('tail',320,512,2,4))
    from moe.fast_moe import FastMoE
    from v320 import Vector
    from epilogue import Restore
    vec={}
    slots={}
    fronts={}
    rolls={}
    downs={}
    flat={}
    qb={}
    inverse={}
    publish={}
    short={}
    windows={}
    wob={}
    shares={}
    duals={}
    ends={}
    packed_w2=set()
    tail={}
    local={}
    if args.modelslim_nz:
        from nzrank import Local
        from types import SimpleNamespace
        local['direct']=Local(stream,0)
    if args.stream_ep is not None:
        from ep8rank import Local as EpLocal
        # Use the same global ID rotation on both participants. The second
        # participant looks up its own experts in that same set of IDs.
        owner=args.stream_ep+(dist.get_rank() if args.pair_ep else 0)
        local['direct']=EpLocal(owner,0)
    for name in args.modes:
        if name.startswith('ep'):
            assert args.stream_ep is not None
            local[name]=EpLocal(owner,int(name.split('+')[0][2:]))
            methods[name]=methods['direct']
            assert set(name.split('+')[1:]) <= {'qb9','wb5','cmp4','sa2','cp9','win2','b'}
        if name.startswith('nz'):
            assert args.modelslim_nz
            kind=int(name.split('+')[0][2:])
            local[name]=Local(stream,kind)
            methods[name]=methods['direct']
            if kind in (2,5):
                assert 'gs0' in name.split('+')
                flat[name]=SimpleNamespace()
            else:assert 'gs0' not in name.split('+')
        if name.startswith('s4_'):
            from s4mm import S4
            variant,policy=map(int,name[3:].split('+')[0].split('x'))
            methods[name]=('tail',320,1024,2,4)
            slots[name]=S4(stream,variant,policy,args.s4_width)
            if slots[name].width:assert slots[name].width==args.s4_width
        if name.startswith(('s4_','nz','ep')):
            for flag in name.split('+')[1:]:
                if name.startswith('nz'):
                    assert flag in ('gs0','dg4','sh11x-1','dh3x1','qb9','wb5','cmp4','sa2','cp9','win2','b','early')
                if flag.startswith(('flat','w2')):
                    assert (variant,policy)==(13,2)
                    if flag.startswith('flat'):
                        from flat import Flat
                        tile,order=map(int,flag[4:].split('x'))
                        flat[name]=slots[name]=Flat(stream,tile,order)
                        assert not flat[name].down.width
                    else:
                        from w2tile import Tile
                        tile,order=map(int,flag[2:].split('x'))
                        op=Tile(stream,tile,order)
                        assert not op.width
                        slots[name].w2=op
                elif flag.startswith(('td','tm')):
                    assert name in flat and name not in downs and flat[name].token_down is None
                    if flag.startswith('tm'):
                        from tdmix import Mixed
                        op=downs[name]=Mixed(stream,int(flag[2:]))
                    else:
                        from token_down import Down
                        op=flat[name].token_down=Down(stream,int(flag[2:]))
                    if op.width:
                        assert op.width==args.w2_width
                        packed_w2.add(name)
                elif flag.startswith('dg'):
                    from dualgate import Dual
                    assert 'early' in name.split('+') and name in flat and 'gs0' in name.split('+')
                    duals[name]=Dual(stream,int(flag[2:]))
                elif flag.startswith(('sh','dh')):
                    from share import Share
                    up,down=map(int,flag[2:].split('x'))
                    for stage in stages:
                        if flag.startswith('dh') and stage.main:continue
                        op=shares[stage.main,name]=Share(stage.side,up,down)
                        for m in stage.shared:op.prepare(m)
                elif flag.startswith('rx'):
                    from rollpair import pair
                    assert name not in rolls
                    rolls[name]=pair(int(flag[2:]))
                elif flag.startswith('wb'):
                    from wob import WoB,pack
                    wob[name]=WoB(stream,int(flag[2:]))
                    for stage in stages:
                        if not hasattr(stage,'b_banks'):
                            stage.b_banks=[pack(a.ob) for a in stage.layers]
                elif flag.startswith('end'):
                    from flatend import End
                    assert name in flat and name not in downs
                    ends[name]=End(stream,int(flag[3:]))
                elif flag.startswith('win'):
                    from window import Window
                    for stage in stages:
                        w=windows[stage.main,name]=Window(stream,int(flag[3:]),stage.t)
                        w.bind(stage.pos)
                elif flag.startswith('sa'):
                    from shortkv import Short
                    short[name]=Short(stream,int(flag[2:]))
                    short[name].bind(stages[0].pos)
                elif flag.startswith('cmp'):
                    from compressed import Publish
                    target=stages[0].side if 'kv' in name.split('+') else stream
                    publish[name]=Publish(target,int(flag[3:]))
                elif flag.startswith('cp'):
                    from cp32 import CP32,pack
                    assert name in publish
                    target=stages[0].side if 'kv' in name.split('+') else stream
                    publish[name].project=CP32(target,int(flag[2:]))
                    for a in stages[0].layers:
                        if a.src==a.layer_id and a.ratio==2 and not hasattr(a,'c2_bank'):
                            a.c2_bank=pack(a.fc)
                elif flag.startswith('inv'):
                    from wo_inverse import Inverse
                    inverse[name]=Inverse(stream,int(flag[3:]))
                elif flag.startswith('res'):
                    from resident import Resident
                    assert name in flat
                    flat[name].resident=Resident(stream,int(flag[3:]))
                elif flag.startswith('gs'):
                    from splitgate import Split
                    assert name in flat
                    flat[name].gate=Split(stream,int(flag[2:]))
                elif flag.startswith('qb'):
                    from qb8 import Project,pack
                    assert name not in qb
                    qb[name]=Project(stream,int(flag[2:]))
                    parts=qb[name].parts
                    for stage in stages:
                        if not hasattr(stage,'qb_banks'):stage.qb_banks={}
                        if parts not in stage.qb_banks:
                            stage.qb_banks[parts]=[pack(a.qb,parts) for a in stage.layers]
                else:assert flag in ('b','c','d','early','kv')
            if name.startswith('s4_'):
                vec[name]=slots[name].merge
                tail[name]=Restore(stream,2)
        if name.startswith('narrow'):
            from narrow import Narrow
            for flag in name.split('+')[1:]:
                if flag in ('d0','d1','d2'):
                    from mixdown import Down
                    downs[name]=Down(stream,int(flag[-1]))
                elif flag in ('asc','pto'):
                    from pto_qkv import hybrid
                    rolls[name]=hybrid(flag+'_early')
                else:
                    assert flag in ('b','c','d','wait')
            methods[name]=('tail',320,1024,2,4)
            slots[name]=Narrow(stream,name.removeprefix('narrow').split('+',1)[0])
            vec[name]=slots[name].merge
            tail[name]=Restore(stream,2)
        if name.startswith('slot'):
            from slot_gemm import SlotGemm
            if '_' in name:
                suffix=name.split('_',1)[1].split('+',1)[0]
                if suffix in ('asc_front','pto_front'):
                    from front import Front
                    fronts[name]=Front(suffix.split('_')[0])
                elif suffix!='b':
                    from pto_qkv import hybrid
                    rolls[name]=hybrid(suffix)
            methods[name]=('tail',320,1024,2,4)
            slots[name]=SlotGemm(stream,name[4:].split('_',1)[0])
            vec[name]=Vector(stream,2)
            tail[name]=Restore(stream,2)
        if name.startswith(('wd','wj','wr','wi')) and name[2:].isdigit():
            stub={'wd':'direct','wj':'jpace','wr':'tail','wi':'interleave'}[name[:2]]
            methods[name]=(stub,320,1024,2,4)
            vec[name]=Vector(stream,int(name[2]))
            if name[1] in 'ri':tail[name]=Restore(stream,int(name[3]))
        if name.startswith(('restore','rvec')):
            methods[name]=methods['tail']
            tail[name]=Restore(stream,int(name[-1]))
            if name.startswith('rvec'):vec[name]=Vector(stream,2)
        if name.startswith(('avec','jvec')):
            methods[name]=methods['direct' if name[0]=='a' else 'jpace']
            vec[name]=Vector(stream,int(name[-1]))
    if ep>1 and args.stream_ep is None:
        from ep_rank import check_meta
        assert not tail and not vec and not packed
        methods={'direct':('tail',256,512,2,4)}
        for name in args.modes[1:]:
            assert name[0] in 'ti'
            a,b=map(int,name[1:].split('x'))
            methods[name]=('tail' if name[0]=='t' else 'interleave',a,b,2,4)
    def execute(layout,name):
        mode,up,down,a,b=methods[name]
        def mm(q,tags,w,sc,tile,sched):
            k=q.shape[1]
            return torch.ops.lx_a3_stream.gemm(q,tags,w,sc,tile,a if k==5120 else b)
        out=[]
        for stage in stages:
            stage.local_nz=local.get(name)
            stage.dual=duals.get(name) if stage.main else None
            stage.shared_mm=shares.get((stage.main,name),FastMoE.shared)
            stage.wob=wob.get(name)
            stage.short=short.get(name) if stage.main else None
            stage.window=windows.get((stage.main,name))
            stage.publisher=publish.get(name) if stage.main else None
            stage.inverse=inverse.get(name)
            stage.qb_fused=qb.get(name)
            stage.flat=flat.get(name) if stage.main else None
            stage.early_shared=stage.main and 'early' in name.split('+')
            stage.overlap_kv=stage.main and 'kv' in name.split('+')
            if stage.overlap_kv:assert stage.flat
            stage.down=downs.get(name) if stage.main else None
            stage.wait_down=stage.main and ('wait' in name.split('+') or stage.down is not None)
            stage.front=fronts.get(name)
            stage.roll=rolls.get(name)
            stage.finish=ends[name] if stage.main and name in ends else tail.get(name)
            stage.merge=vec.get(name,torch.ops.lx_a3_sparse.merge)
            stage.mm=packed if layout=='packed' else slots.get(name,mm)
            out.extend(stage.run(f'{mode}@{up}x{down}'))
        return out
    def update(j):
        for stage,values in zip(stages,inputs):
            stage.data[0][0][0].copy_(values[j])
            stage.selection.copy_(stage.recorded[j])
    def reset(layout):
        if banks:banks.switch(layout)
    layouts={'nz':args.modes}
    if args.s4_width:
        special=[k for k in args.modes if k.startswith('s4_') and slots[k].width]
        assert special
        layouts={'nz':[k for k in args.modes if k not in special],'s4':[k for k in special if k not in packed_w2]}
        if packed_w2:
            assert args.w2_width
            layouts['s4d']=[k for k in special if k in packed_w2]
        if not layouts["s4"]:del layouts["s4"]
        assert all(layouts.values())
    def layout_for(name):
        if name in packed_w2:return 's4d'
        return 's4' if name in layouts.get('s4',[]) else 'nz'
    if packed:layouts['packed']=['direct','jpace']
    assert args.modes[0]=='direct'
    graphs={}
    times={}
    refs={}
    kv_refs={}
    ring_refs={}
    check_kv=bool(publish) or any("kv" in name.split("+") for name in args.modes)
    checks=[0,count//2,count-1]
    def validate(layout,name):
        g,out=graphs[layout,name]
        for i in checks:
            update(i)
            if fronts:
                for stage in stages:
                    for layer in stage.layers:
                        layer.swa[126:126+stage.t].fill_(-77.)
            if check_kv:
                sources=[layer for layer in stages[0].layers if layer.src==layer.layer_id]
                assert len(sources)==4
                targets=[a.long[126//a.ratio:132//a.ratio] for a in sources]
                for cache in targets:cache.fill_(float('nan'))
                rings=[a.ring for a in sources if a.ratio==2]
                for ring in rings:
                    ring[30:].fill_(float('nan'))
                    ring[:4].fill_(float('nan'))
            g.replay()
            stream.synchronize()
            if check_kv:
                ring=torch.cat([z for a in rings for z in (a[30:],a[:4])]).cpu()
                assert torch.isfinite(ring).all() and torch.equal(ring_refs.setdefault(i,ring),ring),(name,i,'C2 ring')
                kv=torch.cat(targets).cpu()
                assert torch.isfinite(kv).all() and torch.equal(kv_refs.setdefault(i,kv),kv),(name,i,'compressed KV')
            rows=[[a.cpu() for a in row] for row in out]
            if args.pair_ep and name=='direct':
                for col in (0, 8, 11):
                    v=torch.cat([row[col].flatten() for row in rows]).npu()
                    other=v.clone()
                    dist.broadcast(other,0)
                    assert torch.equal(other.cpu(),v.cpu()), ('ranks disagree',i,col)
                print('two EP8 ranks agree',owner,i,flush=True)
            if fronts:
                for row in rows:
                    assert (row[16]!=-77.).any(-1).all()
            if i not in refs:
                assert (layout,name)==('nz','direct')
                refs[i]=rows
            for j,(r,row) in enumerate(zip(refs[i],rows)):
                stage=stages[int(j>=40)]
                assert torch.equal(row[8],stage.recorded[i,j if j<40 else j-40].cpu())
                if ep>1 and args.stream_ep is None:
                    cap=stage.gate[0].e//ep
                    live=check_meta(row[8],cap,row[12],row[13])
                    # Check the combined output with an independent CPU gather.
                    scores,ids,shared,values,result,idx=row[7:13]
                    local_sum=torch.zeros_like(shared,dtype=torch.float32)
                    for k in range(ids.size(1)):
                        pos=idx.view_as(ids)[:,k].long()
                        selected=values[pos.clamp_min(0)].float()
                        selected[pos<0]=0.
                        local_sum+=selected*scores[:,k:k+1].bfloat16().float()
                    assert torch.equal(result,local_sum.bfloat16()+shared),(name,i,j,'combine')
                for col,(x,y) in enumerate(zip(r,row)):
                    if j<40 and name in flat and name not in local and col in (12,13):
                        # Sorted reference has an inverse permutation and packed expert+count.
                        assert torch.equal(row[12],torch.arange(36,dtype=torch.int32))
                        assert torch.equal(row[13],(r[13][r[12].long()]>>8))
                        continue
                    if j<40 and col==10 and name in local and local[name].end:
                        # Fused combine has no standalone weighted BF16 tensor.
                        continue
                    if col==10 and ep>1 and args.stream_ep is None:x,y=x[:live],y[:live]
                    if col==10 and name in tail and tail[name].mode:continue
                    if col==11 and methods[name][0]=='jpace' and j not in (39,42):continue
                    assert torch.isfinite(y).all() and torch.equal(x,y),(layout,name,i,j,col,int((x!=y).sum()))
        print('checked',layout,name,checks,flush=True)
    if args.convert:
        from narrow import convert_up
        # Keep the original FFN outputs on the host, then drop the original
        # capture before replacing the W1 storage it references.
        execute('nz','direct')
        stream.synchronize()
        old=torch.npu.NPUGraph()
        with torch.npu.graph(old,stream=stream):
            original_rows=execute('nz','direct')
        reference_nz=[]
        for j in range(count):
            update(j)
            old.replay()
            reference_nz.append(torch.cat([row[11] for row in original_rows]).cpu())
        stream.synchronize()
        del original_rows,old
        target=stages[0]
        assert len(target.routed)==40
        for i,(up,down) in enumerate(target.routed):
            target.routed[i]=convert_up(up),down
            stream.synchronize()
        del up
        print('converted NZ W1',len(target.routed),flush=True)
    for layout,modes in layouts.items():
        reset(layout)
        for name in modes:
            execute(layout,name)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):out=execute(layout,name)
            graphs[layout,name]=g,out
            times[layout,name]=[None]*count
            validate(layout,name)
    rng=random.Random(args.seed)
    for start in range(0,count,args.chunk):
        order=list(layouts)
        if (start//args.chunk)%2==0:order.reverse()
        for layout in order:
            reset(layout)
            modes=list(layouts[layout])
            for i in range(-4,args.chunk):
                j=start+i
                update(j)
                rng.shuffle(modes)
                ev={}
                for name in modes:
                    a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                    a.record()
                    graphs[layout,name][0].replay()
                    b.record()
                    ev[name]=a,b
                stream.synchronize()
                if i>=0:
                    for name,(a,b) in ev.items():times[layout,name][j]=round(a.elapsed_time(b),6)
        print('completed',start+args.chunk,flush=True)
    for (layout,name),ms in times.items():
        meta={'ep':ep} if ep>1 else {}
        if args.pair_ep:
            vec=torch.tensor(ms,dtype=torch.float32,device='npu')
            both=[torch.empty_like(vec) for _ in range(2)]
            dist.all_gather(both,vec)
            if dist.get_rank():
                continue
            pair_ms=[v.cpu().tolist() for v in both]
            ms=list(map(max,zip(*pair_ms)))
            meta.update(pair_ms=pair_ms,owners=[owner,owner+1],allreduces=86)
        print(json.dumps(dict(layout=layout,mode=name,seed=args.seed,**meta,avg=st.mean(ms),p95=sorted(ms)[int(.95*len(ms))],ms=ms)),flush=True)
    if banks:
        reset('nz')
        validate('nz','direct')

    if args.check_outputs:
        # Snapshot before the next replay. Some projection buffers are shared
        # by captured graphs. Compare all 43 materialized layer outputs.
        for name in args.check_outputs:
            assert methods[name][0]!='jpace'
        reference=[]
        for name in ['direct',*args.check_outputs]:
            layout=layout_for(name)
            reset(layout)
            g,out=graphs[layout,name]
            for j in range(count):
                update(j)
                g.replay()
                values=torch.cat([row[11] for row in out]).cpu()
                assert values.shape==(40*6+3*5,5120)
                if name=='direct':
                    assert torch.isfinite(values).all()
                    if args.convert:
                        assert torch.equal(reference_nz[j],values),('converted NZ',j,int((reference_nz[j]!=values).sum()))
                    reference.append(values)
                else:
                    assert torch.equal(reference[j],values),(name,j,int((reference[j]!=values).sum()))
        if args.convert:
            print('conversion checked',count,43,count*values.numel(),flush=True)
        print('all outputs',count,43,count*values.numel(),*args.check_outputs,flush=True)

    if args.profile:
        import torch_npu.profiler as prof
        layout=layout_for(args.modes[-1])
        reset(layout)
        g=graphs[layout,args.modes[-1]][0]
        for _ in range(5):g.replay()
        stream.synchronize()
        with prof.profile(activities=[prof.ProfilerActivity.NPU],on_trace_ready=prof.tensorboard_trace_handler(args.profile),
                          experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0)):
            for i in range(7):
                update(i)
                g.replay()
            stream.synchronize()
