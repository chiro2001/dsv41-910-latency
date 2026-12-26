"""Optional TP8 BF16 output projections for immutable, unquantized Wo weights."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu as n

_seen_a, _captured_a = set(), set()
_seen_b, _captured_b = set(), set()
_layouts = Counter()
_layers = {k: set() for k in ('a5', 'a6', 'b5', 'b6')}


def coverage():
    return dict(layouts=dict(_layouts), **{k: len(v) for k, v in _layers.items()})


@lru_cache(maxsize=1)
def initialize():
    torch.ops.load_library(str(Path(__file__).resolve().parents[1] / 'qkv/build/wo8.so'))


def pack(weight, down, ordered=False):
    k = 1024 if down else 4096
    w = n.npu_format_cast(weight, 2) if n.get_npu_format(weight) not in (0, 2) else weight
    w = (w.t() if down else w.squeeze(0)).contiguous()
    if ordered:
        groups = torch.arange(20)
        direction = 1 - 2 * (groups % 2)
        first = groups // 2 - groups % 2
        order = (first[:, None] + direction[:, None] * torch.arange(16)) % 16
        idx = (order + 16 * groups[:, None]).flatten().to(w.device)
        tiled = w[:, :960].view(16, 16, 16, 20, 48).permute(3, 0, 1, 4, 2)
        main = tiled.contiguous().view(320, -1).index_select(0, idx)
        tail = w[:, 960:].view(256, 16, 2, 32).permute(2, 0, 3, 1)
        return torch.cat((main.flatten(), tail.contiguous().flatten()))
    parts = [(0, 8, 224), (1792, 16, 208)] if down else [(0, 16, 48), (768, 8, 32)]
    return torch.cat([w[:, i:i+m*b].view(k//16, 16, m, b).permute(2, 0, 3, 1).contiguous().view(-1)
                      for i, m, b in parts])


def supported(x, w, shape):
    return (isinstance(x, torch.Tensor) and x.shape[1:] == shape and x.size(0) in (5, 6)
            and x.dtype == torch.bfloat16 and x.device == w.device and x.is_contiguous()
            and n.get_npu_format(x) in (0, 2) and x.data_ptr() % 32 == 0)


def check(proj, native, packed, shape, desc):
    # Use a local generator. Never reset the engine's sampler RNG.
    gen = torch.Generator(device=packed.device).manual_seed(15907)
    for t in (6, 5):
        for _ in range(2):
            x = torch.randn((t, *shape), generator=gen, device=packed.device).bfloat16()
            ref, trial = native(x).cpu(), proj(x).cpu()
            if (ref.dtype != trial.dtype or not torch.isfinite(ref).all()
                    or not torch.equal(trial, ref)):
                raise RuntimeError(f'LX_WO8 {desc} preflight mismatch at T={t}. Use fast-qb.')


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
    ordered = n.get_npu_format(wa) in (0, 2)
    layout = f'{int(n.get_npu_format(wa))}/{int(n.get_npu_format(wb))}'
    pa, pb = pack(wa, False, ordered), pack(wb, True)

    def local_a(x):
        return torch.ops.lxr_wo8.project(x.view(-1, 4096), pa, False, ordered).unsqueeze(1)

    def local_b(x):
        return torch.ops.lxr_wo8.project(x, pb, True, False)

    check(local_a, old_a, pa, (1, 4096), 'Wo_A')
    check(local_b, lambda x: old_b(lb, x, None), pb, (1024,), 'Wo_B')

    def project_a(o_proj_input):
        x = o_proj_input
        if not supported(x, pa, (1, 4096)):
            return old_a(x)
        _seen_a.add(x.size(0))
        if torch.npu.is_current_stream_capturing():
            _captured_a.add(x.size(0))
            _layers['a' + str(x.size(0))].add(id(impl))
        return local_a(x)

    def project_b(layer, x, bias=None, **kwargs):
        if layer is not lb or bias is not None or kwargs or not supported(x, pb, (1024,)):
            return old_b(layer, x, bias, **kwargs)
        _seen_b.add(x.size(0))
        if torch.npu.is_current_stream_capturing():
            _captured_b.add(x.size(0))
            _layers['b' + str(x.size(0))].add(id(impl))
        return local_b(x)

    # Only replace the two local GEMMs. Leave TP collectives on the original caller.
    impl._wo_a_bmm = project_a
    lb.quant_method.apply = project_b
    impl._lx_wo_bound = True
    _layouts[layout] += 1
    return True


def bind_model(model):
    count = sum(bind(a) for a in model.modules())
    print('LX_WO8 paired and checked', count, flush=True)
