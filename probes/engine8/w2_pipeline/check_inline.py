"""One-DIE check against the separate W8, Gate, W4 and SIO-tail implementation."""

from check import ROOT, B, I, stack_inputs
from shared import Shared, load_custom, share8, SimpleNamespace
import ctypes as ct
import torch
import torch_npu


def setup():
    lib = ct.CDLL(str(ROOT / "build/libtp_step.so"))
    for fn in (lib.run_stack, lib.run_inline):
        fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
        fn.restype = None
    lib.run_activation.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    lib.run_solo.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_void_p)]
    lib.run_activation.restype = None
    lib.run_solo.restype = None
    return lib


def gate_ref(x, w, bias):
    logits = torch.mm(x, w.t(), out_dtype=torch.float32)
    return select_ref(logits, bias)


def select_ref(logits, bias):
    scores, ids, _ = torch_npu.npu_moe_gating_top_k(
        logits,
        k=6,
        bias=bias,
        group_select_mode=1,
        renorm=0,
        norm_type=2,
        out_flag=False,
        routed_scaling_factor=1.5,
    )
    return logits, ids, scores


def equal(actual, ref, stage):
    a, b = actual.cpu().contiguous(), ref.cpu().contiguous()
    assert a.dtype == b.dtype and a.shape == b.shape, stage
    assert torch.isfinite(a).all(), stage
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise RuntimeError(
            f"{stage} differs from the reference. Check the vLLM-Ascend custom_transformer OPP before timing."
        )


def check_activation(lib, stream):
    load_custom()
    for k in range(80):
        raw = torch.randint(-2800000, 2800000, (6, 576), dtype=torch.int32, device="npu")
        ws = (torch.rand(576, device="npu") - 0.5) * 0.0004
        sx = torch.rand(6, device="npu") * [0.001, 0.01, 0.1, 1.0][k % 4]
        if k == 79:
            raw.zero_()
        spec = SimpleNamespace(
            swiglu_limit=10.0, layer=SimpleNamespace(gate_up_proj=SimpleNamespace(weight_scale_fp32=ws))
        )
        a, b = share8._swiglu(spec, raw, sx)
        c, d = torch.empty_like(a), torch.empty_like(b)
        p = (ct.c_void_p * 5)(*(x.data_ptr() for x in [raw, ws, sx, c, d]))
        lib.run_activation(stream, p)
        equal(c, a, ("activation", k))
        equal(d, b, ("activation scale", k))
    print("W8 activation: 80 passes", flush=True)


def check_solo(lib, side, grid):
    q, sx, up, spec, down, sd = side.nodes[0]
    ws = spec.layer.gate_up_proj.weight_scale_fp32
    # Invert share8._pack to obtain an independent INT32 down reference.
    plain = down.permute(1, 3, 0, 2).contiguous().view(288, 5120)
    weight = plain.cpu().int()

    def reference():
        raw = torch.ops.lxr_share8.up(q, up, side.up)
        a, s = share8._swiglu(spec, raw, sx)
        y = torch.ops.lxr_share8.down(a, down, sd, s, side.down, None)
        z = (a.cpu().int() @ weight).to(a.device)
        return raw, z, a, s, y

    outputs = [torch.empty_like(x) for x in reference()]
    buffers = [q, sx, up, ws, down, sd] + outputs
    assert all(x.device == q.device and x.is_contiguous() for x in buffers)
    p = (ct.c_void_p * 11)(*(x.data_ptr() for x in buffers))

    def issue():
        lib.run_solo(torch.npu.current_stream().npu_stream, grid, p)

    def compare(i):
        for j, (v, r) in enumerate(zip(outputs, reference(), strict=True)):
            equal(v, r, ("W8", grid, i, j))

    issue()
    compare(-1)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        issue()
    for i in range(64):
        side.change()
        if i == 3:
            q.zero_()
        graph.replay()
        compare(i)
    print(grid, "W8: 1 eager + 64 replays passed", flush=True)


def check():
    if not __debug__ or torch.npu.get_device_name(0) != "Ascend910_9382":
        raise RuntimeError("Run on a 910C DIE with Python checks enabled")
    torch.npu.set_device(0)
    torch.manual_seed(203)
    a, _ = stack_inputs()
    lib = setup()
    stream = torch.npu.current_stream().npu_stream
    check_activation(lib, stream)
    for grid in (24, 20):
        side = Shared(lib, grid, 1, [0], 77, ())
        check_solo(lib, side, grid)
        q, sx, up, spec, down, sd = side.nodes[0]
        ws = spec.layer.gate_up_proj.weight_scale_fp32

        def empty(n, dtype):
            return torch.empty(6, n, dtype=dtype, device="npu")

        x = empty(5120, B)
        weight = torch.randn(384, 5120, device="npu").mul_(0.01).bfloat16()
        packed = weight.view(12, 32, 320, 16).transpose(1, 2).contiguous()
        bias = torch.randn(384, device="npu") * 0.01
        tensors = a + [
            q,
            sx,
            up,
            ws,
            down,
            sd,
            empty(576, I),
            empty(5120, I),
            empty(288, torch.int8),
            torch.empty_like(sx),
            x,
            packed,
            empty(384, torch.float32),
            bias,
        ]
        ptr = (ct.c_void_p * len(tensors))(*(v.data_ptr() for v in tensors))
        width = 48 if grid == 24 else 60
        for run in range(9):
            side.change()
            sx.uniform_(0.001, 0.09)
            if run == 0:
                x.zero_()
                q.zero_()
            else:
                x.normal_()
            logits, ids, scores = gate_ref(x, weight, bias)
            a[26].copy_(ids)
            a[27].copy_(scores)
            a[28].copy_(side.compute(0))
            expected = {}
            for mode in [34, 15, 16, 17, 18] if grid == 24 else [24, 11, 12, 13, 14]:
                a[21][16384:].zero_()
                a[21][16384 : 16384 + width * 32].fill_(1)
                a[22].zero_()
                if mode < 20:
                    a[28].zero_()
                if mode in (12, 14, 16, 18):
                    a[26].zero_()
                    a[27].zero_()
                    tensors[50].zero_()
                for i in (0, 9, 10, 11, 12, 13, 15, 16, 18, 20, 23, 25, 29, 37):
                    tensors[i].zero_()
                (lib.run_stack if mode >= 20 else lib.run_inline)(stream, 6, 1, 100 + mode, ptr)
                torch.npu.synchronize()
                for i in (26, 27, 28, 37, 25, 29, 23, 0, 9, 10, 11, 12, 13, 15, 16, 18, 20, 21, 22):
                    t = tensors[i].cpu().contiguous()
                    if mode >= 20:
                        expected[i] = t
                    else:
                        if not torch.equal(t.view(torch.uint8), expected[i].view(torch.uint8)):
                            raise AssertionError(
                                (
                                    mode,
                                    run,
                                    i,
                                    (t != expected[i]).sum().item(),
                                    t.flatten()[:6],
                                    expected[i].flatten()[:6],
                                )
                            )
                if mode in (12, 14, 16, 18):
                    assert torch.equal(tensors[50].cpu().view(torch.uint8), logits.cpu().view(torch.uint8))
        print(grid, "PASS", flush=True)


if __name__ == "__main__":
    check()
