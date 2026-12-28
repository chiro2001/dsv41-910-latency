"""Compare W1 traversal orders with 18 or 21 Cube cores on one visible 24-Cube 910C."""
import ctypes as C
import os
from pathlib import Path
import sys

import torch
import torch_npu


def masks(experts):
    # Six token masks with two 32-bit words each. Prefix reserved for routing IDs.
    words = [0] * 48
    for j, expert in enumerate(experts):
        words[36 + (j % 6) * 2 + expert // 32] |= 1 << (expert % 32)
    return torch.tensor(words, dtype=torch.int64).int().npu()


@torch.inference_mode()
def main(path):
    if not __debug__ or os.environ.get('TASK_QUEUE_ENABLE') != '0':
        raise RuntimeError('Use TASK_QUEUE_ENABLE=0 and keep assertions enabled')
    torch.npu.set_device(0)
    name = torch.npu.get_device_name(0).lower()
    if '910_93' not in name and '910c' not in name:
        raise RuntimeError('This probe is for a 910C')
    available = torch.npu.get_device_limit(0)['cube_core_num']
    if available < 18:
        raise RuntimeError('The probe uses 18 Cube cores')
    lib = C.CDLL(str(Path(path).resolve()))
    launch = lib.w1_probe
    launch.argtypes = [C.c_void_p] * 6 + [C.c_uint32]
    launch.restype = C.c_int
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        gen = torch.Generator(device='npu').manual_seed(976)
        weights = torch.empty((48, 72, 5120, 32), device='npu', dtype=torch.int8)
        for w in weights:
            w.random_(-127, 128, generator=gen)
        scales = torch.full((48, 4608), 2.0**-15, dtype=torch.float32, device='npu')
        scales = scales.view(torch.int32).long()
        x = torch.empty((12, 2560), device='npu', dtype=torch.int8)
        ref = torch.empty((48, 12, 4608), device='npu', dtype=torch.float16)
        alt = torch.empty_like(ref)
        cases = [[], [47], [0, 32], [31, 32, 47], [2, 2, 7, 2, 8, 9, 31, 47],
                 [3, 4, 12, 28, 39, 44], list(range(0, 48, 2)), list(range(12, 48))]
        # Check all possible numbers of local experts including small
        # populations that cannot supply the requested staggered prefix.
        cases += [[(17*j+29) % 48 for j in range(size)] for size in range(37)]
        plans = 4 if available >= 21 else 2
        for experts in cases:
            ids = masks(experts)
            x.random_(-127, 128, generator=gen)
            for mode in range(plans):
                result = ref if mode==0 else alt
                result.fill_(-128)
                ptrs = [t.data_ptr() for t in (x, ids, weights, scales, result)]
                rc = launch(stream.npu_stream, *ptrs, mode)
                assert rc == 0
                stream.synchronize()
                if mode==0:
                    before = ref.cpu()
                else:
                    assert torch.equal(before.view(torch.int16), alt.cpu().view(torch.int16)), (mode, experts)
            for e, block in enumerate(before):
                # The magnitude of any dequantized dot is at most 10.
                if e in experts:
                    assert torch.isfinite(block).all() and (block.abs() <= 10).all()
                else:
                    assert (block == -128).all()
        print('W1 order verified', plans, 'plans', len(cases), 'masks', len(cases)*ref.numel(), 'FP16 elements per plan')


if __name__ == '__main__':
    main(sys.argv[1])
