"""T6 Engram local WKV probe. No TP communication, process-wide hooks or model files."""
from pathlib import Path

import torch
import torch.nn.functional as F

M, K, N = 6, 6144, 3712
GROUPS = K // 256
BLOCKS = N // 16


def decode_orders(probes):
    """Read the cancellation signature from all 16 output columns of each block."""
    if probes.shape != (N, 96) or probes.device.type != 'cpu':
        raise ValueError('Expected 96 CPU probe results per output channel')
    blocks = probes.reshape(BLOCKS, 16, 96)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        raise ValueError('K traversal varies inside a 16-column block')
    orders = []
    for row in blocks[:, 0].float().tolist():
        hits = [j for j, val in enumerate(row) if val == 96]
        if len(hits) != 1 or hits[0] % 4:
            raise ValueError('Unsupported K traversal start')
        start = hits[0] // 4
        steps = [step for step in (-1, 1) if row[((start + step) % GROUPS) * 4] == 92]
        if len(steps) != 1:
            raise ValueError('Unsupported K traversal direction')
        orders.append((start, steps[0]))
    return orders


def probe_orders(device):
    # Cancellation exposes which of the 24 groups of 256 was accumulated first.
    x = torch.zeros((96, K), dtype=torch.bfloat16, device='cpu')
    x[:, 48::64] = 1
    i = torch.arange(96, device='cpu')
    x[i, i * 64] = 2.**44
    x[i, i * 64 + 16] = -2.**44
    w = torch.ones((N, K), device=device, dtype=torch.bfloat16)
    probes = torch.cat([F.linear(q, w) for q in x.to(device).split(M)])
    return decode_orders(probes.cpu().T.contiguous())


def runs(orders):
    if len(orders) != BLOCKS:
        raise ValueError('Expected 232 column blocks')
    meta = []
    for block, (start, step) in enumerate(orders):
        if type(start) != int or type(step) != int or not 0 <= start < GROUPS or step not in (-1, 1):
            raise ValueError('Invalid K traversal')
        if meta and meta[-1][2:] == [start, step] and meta[-1][1] < 64:
            meta[-1][1] += 16
        else:
            meta.append([block * 16, 16, start, step])
    return meta


def pack(weight, orders):
    """Group at most four adjacent column blocks that have the same traversal."""
    if weight.shape != (N, K) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError('Expected a contiguous BF16 [3712,6144] weight')
    meta = runs(orders)
    blocks = weight.view(BLOCKS, 16, GROUPS, 16, 16)
    packed = weight.new_zeros((len(meta), GROUPS, 16, 4, 16, 16))
    for i, (col, width, start, step) in enumerate(meta):
        indices = [(start + step * j) % GROUPS for j in range(GROUPS)]
        index = torch.tensor(indices, dtype=torch.long, device=weight.device)
        row = blocks[col // 16:(col + width) // 16].index_select(2, index)
        packed[i, :, :, :width // 16] = row.permute(2, 3, 0, 1, 4).contiguous()
    return packed, torch.tensor(meta, dtype=torch.int32, device=weight.device)


def check_equal(got, expected):
    if got.shape != expected.shape or got.dtype != expected.dtype or got.dtype != torch.bfloat16:
        raise ValueError('Unexpected WKV result metadata')
    a, b = got.cpu(), expected.cpu()
    if not torch.isfinite(b).all() or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise RuntimeError('WKV mismatch, keep the native projection')


def prepare(weight, cores, orders=None):
    """Prepare outside capture. Keep weight and the returned callable immutable."""
    import torch_npu
    if weight.device.type != 'npu' or torch_npu.get_npu_format(weight) not in (0, 2):
        raise ValueError('Only base format NPU weights are supported')
    if torch.npu.is_current_stream_capturing():
        raise ValueError('Prepare before graph capture')
    index = weight.device.index
    props = torch.npu.get_device_properties(index)
    limits = torch.npu.get_device_limit(index) if hasattr(torch.npu, 'get_device_limit') else {}
    maximum = min(24, props.cube_core_num, limits.get('cube_core_num') or 24)
    if type(cores) != int or not 1 <= cores <= maximum:
        raise ValueError('Invalid number of Cube cores')
    torch.ops.load_library(str(Path(__file__).parent / 'build/entry.so'))
    w, meta = pack(weight, probe_orders(weight.device) if orders is None else orders)

    def project(x):
        return torch.ops.lxr_limited_wkv.run(x, w, meta, cores)

    g = torch.Generator(device=weight.device).manual_seed(9100)
    for scale in (1., .015625, 8.):
        x = torch.randn((M, K), device=weight.device, generator=g).bfloat16() * scale
        check_equal(project(x), F.linear(x, weight))
    return project
