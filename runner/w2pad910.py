"""TP8 ModelSlim W4A8 compatibility for CANN builds requiring K % 64 == 0.

Only the local routed W2 is extended. The original W1, quantization scales,
correction biases and logical intermediate width remain unchanged.
"""
from functools import wraps
import json

_layers = set()
_seen = set()


def select_k(test):
    """Change layouts only on a recognized CANN tiling restriction."""
    try:
        test(288)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if 'groupedmatmul' not in msg or 'k should be divisible by 64' not in msg:
            raise
        test(320)
        return 320
    return 288


def pad_weight(w):
    import torch
    if w.ndim != 3 or tuple(w.shape[1:]) != (288, 2560) or w.dtype != torch.int8:
        raise ValueError('Expected ModelSlim W2 bytes [E, 288, 2560] before NZ conversion')
    return torch.nn.functional.pad(w, (0, 0, 0, 32))


def pad_activation(x):
    import torch
    if x.ndim != 2 or x.size(1) != 288 or x.dtype != torch.int8:
        raise ValueError('Expected per-token INT8 activation with 288 channels')
    return torch.nn.functional.pad(x, (0, 32))


def probe():
    """Use the same packed NZ dtype, E, M, K and N as a TP8 target W2."""
    import torch
    import torch_npu as n

    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True

    def test(k):
        # Two +1 signed nibbles per byte. Correction is +8 per real channel.
        w = torch.full((384, 288, 2560), 0x11, dtype=torch.int8, device='npu')
        x = torch.ones(36, 288, dtype=torch.int8, device='npu')
        if k == 320:
            w, x = pad_weight(w), pad_activation(x)
        w = n.npu_format_cast(w, 29).view(torch.int32).contiguous()
        sc = torch.full((384, 1, 5120), 0x3f800000, dtype=torch.int64, device='npu')
        bias = torch.full((384, 5120), 8. * 288, dtype=torch.float32, device='npu')
        sx = torch.ones(36, dtype=torch.float32, device='npu')
        group = torch.zeros(384, dtype=torch.int64, device='npu')
        group[:36] = 1
        y = n.npu_grouped_matmul(
            [x], [w], scale=[sc], bias=[bias], per_token_scale=[sx], split_item=2,
            group_type=0, group_list=group, group_list_type=1, output_dtype=torch.bfloat16)[0]
        if y.shape != (36, 5120) or not torch.all(y == 288).item():
            raise RuntimeError(f'Unexpected W4A8 W2 probe result for K={k}')

    return select_k(test)


def coverage():
    return dict(layers=len(_layers), rows=sorted(_seen))


def install():
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod as Method

    original = Method.process_weights_after_loading_modelslim
    down = Method.apply_gmm2
    if getattr(original, '_lx_pad', False):
        return

    @wraps(original)
    def load(self, layer):
        result = original(self, layer)
        w = layer.w2_weight
        if (w.ndim == 3 and w.size(0) in (384, 128) and tuple(w.shape[1:]) == (288, 2560)
                and tuple(layer.w13_weight.shape) == (w.size(0), 5120, 288)):
            if getattr(self, 'use_expert_weight_list', False):
                raise RuntimeError('TP8 W2 pad requires the tensor-based ModelSlim W4A8 path')
            w.data = pad_weight(w.data)
            layer._lx_w2_pad = True
            _layers.add(id(layer))
        return result

    @wraps(down)
    def apply(self, mlp_compute_input, hidden_states, act_out_scale):
        if getattr(mlp_compute_input.layer, '_lx_w2_pad', False):
            _seen.add(hidden_states.size(0))
            hidden_states = pad_activation(hidden_states)
        return down(self, mlp_compute_input, hidden_states, act_out_scale)

    load._lx_pad = True
    Method.process_weights_after_loading_modelslim = load
    Method.apply_gmm2 = apply


if __name__ == '__main__':
    import sys
    from pathlib import Path
    k = probe()
    print('CANN W4A8 TP8 W2 validated K', k, flush=True)
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(dict(k=k, checked=36*5120)) + '\n')
