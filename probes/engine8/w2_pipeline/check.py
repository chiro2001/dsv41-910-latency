"""One-DIE device check. Supply peer payloads up front. No remote mapping or timing."""
import ctypes as ct
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parent
H, T, TOP = 5120, 6, 6
F, B = torch.float32, torch.bfloat16
I, C = torch.int32, torch.int8


def build_inputs(layout, active):
    tp = layout == 'tp'
    e, k = (384, 320) if tp else (48, 2304)
    # Each 64-column NZ plane contains a constant repeated signed nibble.
    # W2 input rows are also constant. The resulting exact FP16 dots depend on
    # both the selected expert and the column plane, including boundary tiles.
    planes = (torch.arange(e)[:, None] + torch.arange(80)[None, :]) % 3 + 1
    nibble = torch.arange(72) % 2 + 1
    packed = (planes.int() * 0x11111111).to('npu')[:, :, None, None]
    w2 = packed.expand(e, 80, k, 8).contiguous().view(e, k, 640)
    mid = (nibble.char() * 17)[:, None].expand(72, k//2).contiguous().view(36, k)
    idx = torch.arange(36, dtype=I)
    if tp:
        ids = (idx * 11 % e).view(T, TOP)
        experts = ids.flatten().long()
    else:
        # Multiple rows per expert, including one more than a group of eight.
        ids = torch.full((36,), -1, dtype=I)
        experts = torch.arange(active) // 9
        for j in range(0, active, 9):
            ids[j:j+9] = (j//9)*256 + min(active-j, 9)
        ids[active:] = -1
        idx[active:] = -1
    rows = 2*active
    expected = (nibble[:rows, None] * k * planes[experts].repeat_interleave(2, dim=0))
    expected = expected.repeat_interleave(64, dim=1).half()
    rand = lambda *s: torch.randn(*s) * 0.03
    inputs = [
        torch.empty(T, H, dtype=B), rand(T, 4, H).to(B), rand(T, 4), rand(T, 4),
        rand(T, 4, 4), rand(24, 4*H), rand(3), rand(24), torch.ones(H, dtype=B),
        torch.empty(T, 4, H, dtype=B), torch.empty(T, H, dtype=B), torch.empty(T, 4),
        torch.empty(T, 4, 4), torch.empty(T, 4), torch.empty(T*(4*H+640)+5120),
        torch.empty(T, H, dtype=C), torch.empty(T),
        torch.randint(-4, 5, (19, 160, 96, 32), dtype=C), torch.empty(T, 1792, dtype=I),
        rand(1792).to(B), torch.empty(T, 1792, dtype=B),
        torch.zeros(32768, dtype=I), torch.zeros(32768, dtype=I),
        torch.empty(72, H, dtype=torch.float16), rand(e, H), rand(36),
    ]
    inputs.extend([ids] if tp else [idx, ids])
    inputs.extend([torch.rand(T, TOP), rand(T, H).to(B), mid, w2,
                   torch.full((e, H), 0x3f800000, dtype=torch.int64)])
    inputs[21][:15360].view(B).copy_(rand(T*H).to(B))
    return [x.contiguous().to('npu') for x in inputs], expected


def prepare(lib, stream, p, mode):
    if mode not in (81, 91):
        return
    fn = lib.run_routed
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_void_p)]
    fn.restype = None
    src = (ct.c_void_p * 9)(*(p[i] for i in (29, 26, 30, 31, 23, 24, 25, 27, 0)))
    fn(stream, 24 if mode == 91 else 20, src)


def run(layout, active, modes):
    args, expected = build_inputs(layout, active)
    lib = ct.CDLL(str(ROOT / 'build' / f'lib{layout}_step.so'))
    launch = lib.run_group if layout == 'tp' else lib.run_ep_wave
    launch.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
    launch.restype = None
    stream = torch.npu.current_stream().npu_stream
    pointers = (ct.c_void_p * len(args))(*(x.data_ptr() for x in args))
    assert len(args) == (32 if layout == 'tp' else 33)
    reference = None
    for code in modes:
        # The count and ready regions each use one 128-byte cache line per tile.
        width = 30 if layout == 'ep' or code in (80, 90, 81, 91) else (60 if code < 70 or 80 <= code < 90 else 48)
        args[21][16384:].zero_()
        args[21][16384:16384+width*32].fill_(1)
        args[22].zero_()
        args[23].zero_()
        if code in (1, 80, 90):
            args[23][:len(expected)].copy_(expected)
        torch.npu.synchronize()
        prepare(lib, stream, pointers, code)
        launch(stream, 6, 1, 100+code, pointers)
        torch.npu.synchronize()
        for ptr, offset in ((21, 18432), (22, 16384)):
            phase = args[ptr][offset:offset+64*32:32].cpu().tolist()
            assert phase == [1]*width + [0]*(64-width), (code, ptr, phase)
        assert torch.equal(args[22][:15360].cpu().view(B), args[0].cpu().flatten()), code
        raw = args[23][:len(expected)].cpu()
        torch.testing.assert_close(raw, expected, rtol=0, atol=0, msg=f'W2 mode {code}')
        result = [args[n].cpu() for n in (0, 9, 10, 11, 12, 13, 15, 16, 18, 20)]
        for n, t in enumerate(result):
            assert torch.isfinite(t).all(), (code, n)
            if reference is not None:
                assert torch.equal(t.view(torch.uint8), reference[n].view(torch.uint8)), (code, n)
        if reference is None:
            reference = result
        print(layout, active, code, 'OK', flush=True)
    del pointers, args


def stack_inputs():
    a, _ = build_inputs('tp', 36)
    # W1 planes carry constant signed nibbles. Use exact powers of two
    # for scale and different signs for the two activation halves.
    planes = (torch.arange(384)[:, None] + torch.arange(9)[None, :]) % 3 + 1
    bits = torch.tensor([17, -1], dtype=C).repeat(6).view(12, 1).expand(12, H//2)
    w = (planes.int()*0x11111111).to('npu')[:, :, None, None].expand(384, 9, H, 8).contiguous()
    a[31].fill_(0x3a800000)
    a.extend([bits.contiguous().view(T, H).to('npu'), torch.rand(T).mul_(.003).add_(.002).to('npu'),
              w, torch.full((384, 576), 0x3a800000, dtype=torch.int64, device='npu'),
              torch.randn(384, 576).to('npu'), torch.empty(72, 576, dtype=torch.float16, device='npu')])
    ref = planes[a[26].cpu().long().flatten()].repeat_interleave(64, dim=1)
    ref = (ref[:, None, :] * torch.tensor([5, -5])[None,:,None]).view(72, 576).half()
    return a, ref


def check_stack():
    args, expected = stack_inputs()
    # Make one token produce all-zero activation rows. Its signed INT4 pair
    # is (0, -8), distinct from the (0, 0) used for the K320 padding.
    args[33][0].zero_()
    lib = ct.CDLL(str(ROOT / 'build' / 'libtp_step.so'))
    launch = lib.run_stack
    launch.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
    launch.restype = None
    stream = torch.npu.current_stream().npu_stream
    pointers = (ct.c_void_p * len(args))(*(x.data_ptr() for x in args))
    assert len(args) == 38
    reference = None
    for code in (*range(50, 60), *range(40, 50), *range(31, 35), *range(21, 25)):
        # The count and ready regions each use one 128-byte cache line per tile.
        width = 30 if code in (44, 54) else (60 if code < 30 or 40 <= code < 50 else 48)
        args[21][16384:].zero_()
        args[21][16384:16384+width*32].fill_(1)
        args[22].zero_()
        args[23].zero_()
        for pos in (0, 9, 10, 11, 12, 13, 15, 16, 18, 20, 25, 29, 37):
            args[pos].zero_()
        torch.npu.synchronize()
        launch(stream, 6, 1, 100+code, pointers)
        torch.npu.synchronize()
        for ptr, offset in ((21, 18432), (22, 16384)):
            phase = args[ptr][offset:offset+64*32:32].cpu().tolist()
            assert phase == [1]*width + [0]*(64-width), (code, ptr, phase)
        assert torch.equal(args[22][:15360].cpu().view(B), args[0].cpu().flatten()), code
        packed = args[29].cpu().view(36, 2, 160)
        assert not packed[:, :, 144:].count_nonzero(), code
        assert not packed[:6, 0].count_nonzero(), code
        assert (packed[:6, 1, :144] == -120).all(), code
        assert not args[25][:6].cpu().count_nonzero(), code
        raw = args[37].cpu()
        torch.testing.assert_close(raw, expected, rtol=0, atol=0, msg=f'W1 mode {code}')
        result = [args[n].cpu() for n in (0, 9, 10, 11, 12, 13, 15, 16, 18, 20, 23, 25, 29)]
        for n, t in enumerate(result):
            assert torch.isfinite(t).all(), (code, n)
            if reference is not None:
                assert torch.equal(t.view(torch.uint8), reference[n].view(torch.uint8)), (code, n)
        if reference is None:
            reference = result
        print('stack', code, 'OK', flush=True)
    del pointers, args


if __name__ == '__main__':
    if not __debug__ or torch.npu.get_device_name(0) != 'Ascend910_9382':
        raise RuntimeError('Run on one visible 910C DIE with Python checks enabled')
    torch.npu.set_device(0)
    torch.manual_seed(1227)
    run('tp', 36, [90, 92, 93, 94, 95, 96, 97, 98, 99, 71, 72, 73, 91,
                   80, 82, 83, 84, 85, 87, 88, 89, 61, 62, 63, 81])
    for live in (0, 7, 36):
        run('ep', live, [1, 2, 3, 4, 5])
    check_stack()
