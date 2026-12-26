"""Run the attention preflight on one device without loading the full model."""
from collections import defaultdict
import json
import os
from pathlib import Path

from weights import require


# Local ordering is the same as the v0.35 decoder and draft module traversal.
GROUPS = {'t5': ('mtp', range(3)), 't6': ('layers', range(2)),
          'c1': ('layers', range(20, 40)), 'c2': ('layers', range(2, 20))}


def sink_plan(root):
    root = root.resolve(strict=True)
    def local(name):
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, 'Expected a local weight file')
        path = (root / path).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(), 'Weight file outside the checkpoint')
        return path
    index = next((name for name in ('quant_model_weights.safetensors.index.json',
                                    'model.safetensors.index.json') if (root / name).is_file()), None)
    require(index, 'Missing checkpoint index')
    mapping = json.loads(local(index).read_bytes())['weight_map']
    files = defaultdict(list)
    for family, (prefix, layers) in GROUPS.items():
        for layer in layers:
            key = f'{prefix}.{layer}.attn.attn_sink'
            require(key in mapping, 'Missing attention sink '+key)
            shard = mapping[key]
            require(shard.endswith('.safetensors'), 'Expected a safetensors shard')
            files[local(shard)].append((family, layer, key))
    return files


def load_sinks(root, device):
    import torch
    from safetensors import safe_open
    tensors = {}
    for path, entries in sink_plan(root).items():
        with safe_open(str(path), framework='pt', device='cpu') as f:
            for family, layer, key in entries:
                require(f.get_slice(key).get_shape() == [64], 'Expected 64 heads for '+key)
                x = f.get_tensor(key)
                require(x.dtype in (torch.bfloat16, torch.float16, torch.float32), 'Unexpected sink dtype')
                tensors[family, layer] = x.to(device=device, dtype=torch.float32)
    return {k: [tensors[k, i] for i in layers] for k, (_, layers) in GROUPS.items()}


def main():
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.utils import enable_custom_op
    from paged_reference import AttentionMismatch, case
    require(enable_custom_op(), 'Native CANN attention is unavailable')
    torch.npu.set_device(0)
    device = 'npu:0'
    torch.ops.load_library(str(Path(__file__).resolve().parents[2] / 'qkv/build/paged.so'))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    model = os.getenv('PAGED_CHECK_MODEL')
    rejected = []
    total = 0
    def check(family, rank, sinks, *, sparse=False, rotate=True, reuse=False):
        nonlocal total
        t = 5 if family == 't5' else 6
        ratio = int(family[1]) if family[0] == 'c' else 0
        row = dict(family=family, rank=rank, sparse=sparse, rotate=rotate, reuse=reuse)
        try:
            checked = case(t, device, stream, ratio=ratio, sinks=sinks, sparse=sparse,
                           rotate=rotate, reuse=reuse)
            require(checked == len(sinks)*4*t*8*512, 'Incomplete attention check')
            total += checked
            row.update(checked=checked)
        except AttentionMismatch as exc:
            row.update(rejected=exc.detail)
            rejected.append(row)
        print('PAGED_CHECK', json.dumps(row), flush=True)

    with torch.inference_mode(), torch.npu.stream(stream):
        # At T5 end 260 the second draft layer spans physical pages
        # [17,61,58] with seed 15041. Exercise both inverse-RoPE modes.
        bias = torch.linspace(-6., 26., 256, dtype=torch.float32)[15].item()
        artificial = [torch.full((8,), bias, dtype=torch.float32, device=device) for _ in range(3)]
        for rotate in (False, True):
            check('t5', 'edge', artificial, rotate=rotate)
        if model:
            loaded = load_sinks(Path(model), device)
        else:
            gen = torch.Generator().manual_seed(15041)
            loaded = {k: [torch.randn(8, generator=gen).to(device) for _ in layers]
                      for k, (_, layers) in GROUPS.items()}
        for rank in range(8 if model else 1):
            for family, tensors in loaded.items():
                sinks = [x[rank*8:rank*8+8] for x in tensors]
                check(family, rank, sinks)
                if family in ('c1', 'c2'):
                    for reuse in (False, True):
                        check(family, rank, sinks, sparse=True, reuse=reuse)
        stream.synchronize()
    print('PAGED_SUMMARY', json.dumps(dict(source='checkpoint' if model else 'synthetic',
          ranks=8 if model else 1, checked=total, rejected=rejected)), flush=True)
    if rejected:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
