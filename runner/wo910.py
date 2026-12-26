"""Optional TP8 BF16 output projections for immutable, unquantized Wo weights."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu as n
from cores910 import device_topology

_seen_a, _captured_a = set(), set()
_seen_b, _captured_b = set(), set()
_layouts = Counter()
_layers = {k: set() for k in ('a5', 'a6', 'b5', 'b6')}
_paths = {k:{} for k in _layers}
_rejected = Counter()
_sio = None  # Only the local two-DIE dummy probe sets this hook.


def coverage():
    return dict(layouts=dict(_layouts), **{k:len(v) for k,v in _layers.items()},
                paths={k:dict(Counter(v.values())) for k,v in _paths.items()},
                rejected=dict(_rejected))


@lru_cache(maxsize=1)
def initialize():
    torch.ops.load_library(str(Path(__file__).resolve().parents[1] / 'qkv/build/wo8.so'))


def order_for(groups):
    g=torch.arange(groups,device='cpu')
    direction=1-2*(g%2)
    first=g//2-g%2 if groups==20 else g-2*(g%2)
    return (first[:,None]+direction[:,None]*torch.arange(16,device='cpu'))%16


@lru_cache(maxsize=16)
def wo_order(device,t):
    """Measure the installed ND path without touching checkpoint storage.

    After cancellation of a large pair in tile i, the 1 in tile j
    survives exactly when j follows i. Each group of 16 columns tests
    all j. Probe T5 and T6 independently on the current worker.
    """
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import grouped_wo_a_projection
    x=torch.ones((t,1,4096),dtype=torch.bfloat16,device=device)
    cols=torch.arange(1024,device='cpu')
    rows=[]
    for i in range(16):
        w=torch.zeros(4096,1024,dtype=torch.bfloat16,device='cpu')
        w[i*256]=2.**48
        w[i*256+16]=-2.**48
        w[(cols%16)*256+128,cols]=1.
        y=grouped_wo_a_projection(x,w[None].to(device),None,1,False)
        rows.append(y[0].view(64,16))
    signature=torch.stack(rows,dim=1).cpu()
    seq=torch.arange(16,device='cpu').expand(64,16)
    legacy=seq.clone()
    legacy[:60]=order_for(20).repeat_interleave(3,dim=0)
    for name,order in [('e',order_for(16).repeat_interleave(4,dim=0)),('d',legacy),('seq',seq)]:
        rank=order.argsort(dim=1)
        if torch.equal(signature,(rank[:,:,None]<=rank[:,None,:]).to(signature.dtype)):
            print('LX_WO8 ND reduction',t,name,flush=True)
            return name
    print('LX_WO8 unrecognized ND reduction, native Wo_A',t,flush=True)
    return 'native'


def pack(weight, down, ordered=False, small=False):
    k = 1024 if down else 4096
    w = n.npu_format_cast(weight, 2) if n.get_npu_format(weight) not in (0, 2) else weight
    w = (w.t() if down else w.squeeze(0)).contiguous()
    if ordered:
        if small:
            idx=(order_for(16)+16*torch.arange(16,device='cpu')[:,None]).flatten().to(w.device)
            main=w.view(16,16,16,16,64).permute(3,0,1,4,2).contiguous().view(256,-1)
            return main.index_select(0,idx).flatten()
        groups = torch.arange(20,device='cpu')
        order = order_for(20)
        idx = (order + 16 * groups[:, None]).flatten().to(w.device)
        tiled = w[:, :960].view(16, 16, 16, 20, 48).permute(3, 0, 1, 4, 2)
        main = tiled.contiguous().view(320, -1).index_select(0, idx)
        tail = w[:, 960:].view(256, 16, 2, 32).permute(2, 0, 3, 1)
        return torch.cat((main.flatten(), tail.contiguous().flatten()))
    parts = [(0, 8, 224), (1792, 16, 208)] if down else [(0, 16, 48), (768, 8, 32)]
    if small:parts=[(0,20,256)] if down else [(0,16,64)]
    return torch.cat([w[:, i:i+m*b].view(k//16, 16, m, b).permute(2, 0, 3, 1).contiguous().view(-1)
                      for i, m, b in parts])


def supported(x, w, shape):
    return (isinstance(x, torch.Tensor) and x.shape[1:] == shape and x.size(0) in (5, 6)
            and x.dtype == torch.bfloat16 and x.device == w.device and x.is_contiguous()
            and n.get_npu_format(x) in (0, 2) and x.data_ptr() % 32 == 0)


def check(proj, native, packed, shape, desc, t):
    # Use a local generator. Never reset the engine's sampler RNG.
    gen = torch.Generator(device=packed.device).manual_seed(15907)
    for _ in range(2):
        x = torch.randn((t, *shape), generator=gen, device=packed.device).bfloat16()
        ref, trial = native(x).cpu(), proj(x).cpu()
        if ref.dtype!=trial.dtype or ref.shape!=trial.shape or not torch.isfinite(ref).all():
            raise RuntimeError(f'LX_WO8 invalid {desc} reference or output metadata at T={t}')
        if not torch.equal(trial,ref):
            print('LX_WO8 rejected',desc,t,'different elements',int((trial!=ref).sum()),flush=True)
            return False
    return True


def measured_path(tag,side,t,owner):
    if tag!='native':
        (_seen_a if side=='a' else _seen_b).add(t)
    if torch.npu.is_current_stream_capturing():
        key=side+str(t)
        _paths[key][id(owner)]=tag
        if tag!='native':
            (_captured_a if side=='a' else _captured_b).add(t)
            _layers[key].add(id(owner))


@torch.inference_mode()
def bind(a):
    if not all(hasattr(a, k) for k in ('wo_a', 'wo_b', 'dsa_attn', 'v41_impl')):
        return False
    impl = a.dsa_attn.dsa_attn.impl
    if getattr(impl, '_lx_wo_bound', False):
        return False
    la, lb = a.wo_a, a.wo_b
    wa, wb = la.weight, lb.weight
    if (getattr(impl, 'n_local_groups', None) != 1 or impl.wo_a is not la or impl.wo_b is not lb
            or wa.dtype != torch.bfloat16 or wb.dtype != torch.bfloat16
            or wa.device.type != 'npu' or wa.device != wb.device
            or wa.shape != (1, 4096, 1024) or wb.shape != (5120, 1024)
            or la.bias is not None or lb.bias is not None or getattr(la, 'weight_scale', None) is not None
            or any('LoRA' in type(l).__name__ for l in (la, lb))
            or type(lb.quant_method).__name__ != 'AscendUnquantizedLinearMethod'):
        return False
    initialize()
    old_a, old_b = impl._wo_a_bmm, lb.quant_method.apply
    layout = f'{int(n.get_npu_format(wa))}/{int(n.get_npu_format(wb))}'
    small = device_topology(wa.device.index)['grid'] == 20
    tags={}
    packed={}
    def local(x,key):
        tag=tags[key]
        fn=torch.ops.lxr_wo8.project20 if tag in ('e','f','g') else torch.ops.lxr_wo8.project
        if key[0]=='b':return fn(x,packed[tag],True,False)
        return fn(x.view(-1,4096),packed[tag],False,tag in ('d','e')).unsqueeze(1)

    for t in (6,5):
        order=wo_order(wa.device,t) if n.get_npu_format(wa) in (0,2) else 'seq'
        if order=='seq':order='g' if small else 'c'
        for side,tag,wt,ref,shape in [('a',order,wa,old_a,(1,4096)),
                                     ('b','f' if small or order=='e' else 'b',wb,
                                      lambda x:old_b(lb,x,None),(1024,))]:
            key=side+str(t)
            tags[key]=tag
            if tag!='native':
                if tag not in packed:
                    packed[tag]=pack(wt,side=='b',tag in ('d','e'),tag in ('e','f','g'))
                if not check(lambda x:local(x,key),ref,packed[tag],shape,'Wo_'+side.upper(),t):
                    tags[key]='native'
            if tags[key]=='native':_rejected[key]+=1
    packed={tag:p for tag,p in packed.items() if tag in tags.values()}

    def project_a(o_proj_input):
        x = o_proj_input
        if not supported(x, wa, (1, 4096)):
            return old_a(x)
        key='a'+str(x.size(0))
        measured_path(tags[key],'a',x.size(0),impl)
        return old_a(x) if tags[key]=='native' else local(x,key)

    def project_b(layer, x, bias=None, **kwargs):
        if layer is not lb or bias is not None or kwargs or not supported(x, wb, (1024,)):
            return old_b(layer, x, bias, **kwargs)
        key='b'+str(x.size(0))
        measured_path(tags[key],'b',x.size(0),impl)
        y=old_b(layer,x,bias,**kwargs) if tags[key]=='native' else local(x,key)
        if _sio is not None and torch.npu.is_current_stream_capturing():
            _sio.projection(a,y)
        return y

    # Only replace the two local GEMMs. Leave TP collectives on the original caller.
    impl._wo_a_bmm = project_a
    lb.quant_method.apply = project_b
    impl._lx_wo_bound = True
    _layouts[layout] += 1
    return True


def bind_model(model):
    count = sum(bind(a) for a in model.modules())
    print('LX_WO8 paired and checked',count,'native fallback',dict(_rejected),flush=True)
