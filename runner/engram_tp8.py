"""Split the two dense Engram WKV outputs over TP8 for BS1, T6.

Keep the original replicated projection for prefill and as a reference. Each
rank retains the entire reduction dimension. Only output channels are split.
"""
import os

import torch
import torch_npu

_ready = set()
_active = set()
_captured = set()
_widths = set()
_live = set()


def coverage():
    return dict(ready=len(_ready), active=len(_active), captured=len(_captured),
                live_checks=len(_live), widths=sorted(_widths))


def signatures(device, cols, nz):
    # Use all 96 possible cancellation positions. These probes identify
    # columns whose dot products use the same K traversal on this device.
    x=torch.zeros((96,6144),dtype=torch.bfloat16,device='cpu')
    x[:,48::64]=1
    i=torch.arange(96,device='cpu')
    x[i,i*64]=2.**44
    x[i,i*64+16]=-2.**44
    inputs=x.to(device).split(6)
    w=torch.ones((cols,6144),device=device,dtype=torch.bfloat16)
    if nz:
        w=torch_npu.npu_format_cast(w,29)
    probes=torch.cat([torch.nn.functional.linear(q,w) for q in inputs]).cpu().T.contiguous()
    blocks=probes.view(cols//16,16,96)
    if not torch.equal(blocks,blocks[:,:1].expand_as(blocks)) or not torch.isfinite(probes).all():
        raise RuntimeError('Unsupported intra-block WKV order')
    return [bytes(row) for row in blocks[:,0,:].contiguous().view(torch.uint8).tolist()]


def plan(device, nz, original_nz):
    from wkv_layout import layout, stripe_shape
    reference=signatures(device,25600,original_nz)
    for size in (3200,3584,3712,3840,4096,4608,5120,6144,6400,7680,8192,10240,12800):
        local=signatures(device,size,nz)
        p=layout(reference,local)
        if p:
            stripes = stripe_shape(p[1],size//16)
            print('LX_WKV orders',len(set(reference)),len(set(local)),'chosen N',size,'stripes',stripes,flush=True)
            return (size,torch.tensor(p[0],device=device,dtype=torch.int64),
                    torch.tensor(p[1],device=device,dtype=torch.int64),stripes)
    raise RuntimeError('No WKV width preserves the measured BF16 reduction order')


def _prepare(layer, tp, prepared, nz, real):
    w = layer.wkv
    old = w.forward
    weight = w.weight
    if w.bias is not None or weight.device.type != 'npu' or weight.dtype != torch.bfloat16:
        raise ValueError('Engram TP8 needs a dense, bias-free BF16 weight')
    nd = weight if torch_npu.get_npu_format(weight) == 2 else torch_npu.npu_format_cast(weight, 2)
    if nd.shape == (6144,25600):
        nd = nd.T
    if nd.shape != (25600,6144):
        raise ValueError('Unexpected Engram TP8 layout')
    width,perm,restore,stripes=prepared
    def pack(r):
        # Reassign complete 16-column blocks without changing any K values.
        piece=nd.reshape(1600,16,6144).index_select(0,perm[r]).view(width,6144)
        return torch_npu.npu_format_cast(piece,29) if nz else piece
    def reorder(x):
        # Gathering along dim 0 keeps rank-major storage. Combine the rank
        # transpose, padding removal and stripe restoration in a single copy.
        y = x.view(8,6,width)
        if stripes:
            count,stride,size = stripes
            z = y[:,:,:count*stride].view(8,6,count,stride)[:,:,:,:size]
            return z.permute(1,2,0,3).contiguous().view(6,25600)
        y = y.transpose(0,1).reshape(6,-1,16)
        return y.index_select(1,restore).reshape(6,25600)
    part = pack(tp.rank_in_group)
    generator = torch.Generator(device=weight.device).manual_seed(8320+len(_ready))
    tests = [torch.randn((6,6144),generator=generator,dtype=torch.float32,device=weight.device).bfloat16()*scale
             for scale in (1.,0.015625,8.)]
    # Validate each column slice independently of the device communication.
    refs = [old(x) for x in tests]
    chunks=[[] for _ in tests]
    for r in range(8):
        other = part if r == tp.rank_in_group else pack(r)
        for x, parts in zip(tests,chunks):
            parts.append(torch.nn.functional.linear(x,other))
    for expected,parts in zip(refs,chunks):
        y=reorder(torch.cat(parts,dim=0))
        if not torch.isfinite(y).all().item() or not torch.equal(expected.cpu(),y.cpu()):
            print('LX_WKV mismatch formats',torch_npu.get_npu_format(weight),torch_npu.get_npu_format(other),
                  'count',(expected!=y).sum().item(),'max',(expected.float()-y.float()).abs().max().item(),flush=True)
            raise RuntimeError('Engram WKV column split changed BF16 values')
    if real:
        # The same deterministic inputs and the replicated reference are
        # available on every rank. Test the actual collective before capture.
        for x,expected in zip(tests,refs):
            joined=tp.all_gather(torch.nn.functional.linear(x,part),dim=0)
            if not torch.equal(reorder(joined).cpu(),expected.cpu()):
                raise RuntimeError('Real TP8 Engram AllGather changed BF16 output')
        _live.add(id(w))
    _widths.add(width)
    _ready.add(id(w))
    print('LX_WKV checked all 8 shards, rank',tp.rank_in_group,'NZ',nz,flush=True)

    def forward(x,*args,**kw):
        if not (isinstance(x,torch.Tensor) and x.shape == (6,6144) and x.dtype==torch.bfloat16
                and x.device==part.device and x.is_contiguous() and not args and not kw):
            return old(x,*args,**kw)
        local = torch.nn.functional.linear(x,part)
        value = reorder(tp.all_gather(local,dim=0))
        _active.add(id(w))
        if torch.npu.is_current_stream_capturing():
            _captured.add(id(w))
        return value
    w.forward = forward


def install():
    from vllm.distributed import get_tp_group
    from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    orig = NPUModelRunner.load_model
    @torch.inference_mode()
    def load(runner,*args,**kwargs):
        result=orig(runner,*args,**kwargs)
        tp=get_tp_group()
        layers=[m for m in runner.model.modules() if isinstance(m,AscendEngram)]
        if tp.world_size!=8 or len(layers)!=2 or _ready:
            raise RuntimeError('Expected TP8 and exactly two Engram layers')
        nz=os.getenv('LX_WKV_NZ','0')=='1'
        real=torch.distributed.get_world_size(tp.device_group)==8
        if not real and os.getenv('LX_SHARD8')!='1':
            raise RuntimeError('Missing TP8 communicator')
        weight=layers[0].wkv.weight
        prepared=plan(weight.device,nz,torch_npu.get_npu_format(weight)==29)
        if real:
            # Even if chip names match, check the local tiling decisions.
            ident=torch.cat([prepared[1].flatten(),prepared[2]]).cpu()
            headers=torch.tensor([prepared[0],len(ident)],device='cpu',dtype=torch.int64)
            for msg in (headers,ident):
                peers=[torch.empty_like(msg) for _ in range(8)]
                torch.distributed.all_gather(peers,msg,group=tp.cpu_group)
                if not all(torch.equal(msg,p) for p in peers):
                    raise RuntimeError('Ranks disagree about the WKV layout')
        for m in layers:
            _prepare(m,tp,prepared,nz,real)
        return result
    NPUModelRunner.load_model=load
