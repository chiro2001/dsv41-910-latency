"""DeepSeek V4.1 Flash shifted mHC, A3 decode, BS=1 with T=6 or 5.

Input weights match DeepseekV41DecoderLayer._mega_mhc_args. The main mHC functions return
new residual, normalized hidden, new post, new comb, new pre, in that order.
Use torch.inference_mode(). Call initialize() once before graph capture.
"""
from pathlib import Path
import math
import torch

H = 5120
MULT = 4
K = H * MULT
NORM_EPS = 1e-20
HC_EPS = 1e-6
ITERS = 20
_LOADED = False


def initialize(*, custom=True):
    """Load before warmup. Avoid initializing any NPU on module import."""
    global _LOADED
    import torch_npu  # noqa: F401
    if not hasattr(torch.ops._C_ascend, "npu_hc_pre_v3"):
        from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op
        bootstrap_custom_op_env()
        import vllm_ascend.vllm_ascend_C  # noqa: F401
        enable_custom_op()
    if custom and not _LOADED:
        torch.ops.load_library(str(Path(__file__).resolve().parent / "build" / "mhc910.so"))
        _LOADED = True


def make_dummy_weights(device="npu", seed=0):
    """Return a reproducible FP32, FP32, FP32, BF16 tuple, generated on CPU.

    The logits are input-dependent. Pre is near 1/4, post near 1/2 and comb
    is biased toward the diagonal, without deleting any Sinkhorn operations.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(24, K, generator=rng, dtype=torch.float32) / math.sqrt(K)
    scale = torch.tensor([0.18, 0.18, 0.25], dtype=torch.float32)
    base = 0.05 * torch.randn(24, generator=rng, dtype=torch.float32)
    base[:8].sub_(math.log(3))
    base[8:].view(4, 4).diagonal().add_(2.5)
    gamma = (1 + 0.02 * torch.randn(H, generator=rng, dtype=torch.float32)).bfloat16()
    return tuple(t.to(device) for t in (projection, scale, base, gamma))


def _norm(x, gamma, eps):
    if gamma is None:
        return x
    if x.device.type == "npu":
        return torch.ops.npu.npu_rms_norm(x, gamma, eps)[0]
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * gamma.float()).to(x.dtype)


def _pre(r, projection, scale, base, pre, norm_eps, hc_eps, iterations):
    return torch.ops._C_ascend.npu_hc_pre_v3(
        r, projection, scale, base, pre, hc_mult=4, hc_sinkhorn_iters=iterations,
        norm_eps=norm_eps, hc_eps=hc_eps)


def _post(x, r, post, comb):
    return torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(0), r.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0)).squeeze(0)


def _cpu_pre(r, projection, scale, base, pre, norm_eps, hc_eps, iterations, *, hf32=False):
    rf = r.flatten(1).float()
    # Optional approximation used in one of the upstream HcPre tests.
    # The V4.1 model reference and this vector implementation retain FP32.
    if hf32:
        projection = (projection.contiguous().view(torch.int32) & -8192).view(torch.float32)
    logits = torch.nn.functional.linear(rf, projection)
    logits = logits * torch.rsqrt(rf.square().mean(-1, keepdim=True) + norm_eps)
    a, b, c = logits.split([4, 4, 16], -1)
    next_pre = torch.sigmoid(a * scale[0] + base[:4]) + hc_eps
    next_post = 2 * torch.sigmoid(b * scale[1] + base[4:8])
    c = (c * scale[2] + base[8:]).view(-1, 4, 4)
    c = c.softmax(-1) + hc_eps
    c = c / (c.sum(-2, keepdim=True) + hc_eps)
    for _ in range(iterations - 1):
        c = c / (c.sum(-1, keepdim=True) + hc_eps)
        c = c / (c.sum(-2, keepdim=True) + hc_eps)
    mix = next_pre if pre is None else pre
    collapsed = (r.float() * mix.unsqueeze(-1)).sum(1).to(r.dtype)
    return collapsed, next_post, c, next_pre


def _cpu_post(x, r, post, comb):
    new_r = x.float().unsqueeze(1) * post.unsqueeze(-1)
    for i in range(4):
        new_r = new_r + r[:, i:i + 1].float() * comb[:, i:i + 1].transpose(1, 2)
    return new_r.to(r.dtype)


def initial_residual(embeddings):
    """Mirror model.py/dspark.py initial residual and pre_mix preparation."""
    r = embeddings[:, None, :].repeat(1, 4, 1)
    pre = embeddings.new_zeros((embeddings.shape[0], 4), dtype=torch.float32)
    pre[:, 0].fill_(1)
    return r, pre


def boot(embeddings, projection, scale, base, gamma, norm_eps=NORM_EPS,
         hc_eps=HC_EPS, iterations=ITERS):
    r, pre = initial_residual(embeddings)
    op = _cpu_pre if r.device.type == "cpu" else _pre
    y, post, comb, new_pre = op(r, projection, scale, base, pre, norm_eps, hc_eps, iterations)
    return r, _norm(y, gamma, norm_eps), post, comb, new_pre


def native_mhc(x, residual, pre, post, comb, projection, scale, base, gamma,
               norm_eps=NORM_EPS, hc_eps=HC_EPS, iterations=ITERS):
    """Unmodified A3 HC-post -> HC-pre-v3 with incoming pre -> RMSNorm."""
    on_cpu = x.device.type == "cpu"
    r = (_cpu_post if on_cpu else _post)(x, residual, post, comb)
    y, next_post, next_comb, next_pre = (_cpu_pre if on_cpu else _pre)(
        r, projection, scale, base, pre, norm_eps, hc_eps, iterations)
    return r, _norm(y, gamma, norm_eps), next_post, next_comb, next_pre


def mega_mhc(x, residual, pre, post, comb, projection, scale, base, gamma,
             norm_eps=NORM_EPS, hc_eps=HC_EPS, iterations=ITERS):
    args=(x,residual,pre,post,comb,projection,scale,base,gamma)
    if (_LOADED and x.device.type=="npu" and x.ndim==2 and x.shape[0] in (5,6)
            and x.shape[1]==H and x.dtype==residual.dtype==gamma.dtype==torch.bfloat16
            and all(z.is_contiguous() for z in args)):
        return fused_mhc(*args,norm_eps,hc_eps,iterations)
    return native_mhc(*args,norm_eps,hc_eps,iterations)


def tail(x, residual, pre, post, comb, gamma=None, norm_eps=NORM_EPS):
    """Final HC-post and collapse. Draft has no final gamma in DSpark."""
    if _LOADED and x.device.type == "npu" and x.shape[0] in (5, 6) and x.shape[1] == H:
        return torch.ops.lxr_mhc910.post_collapse(x, residual, pre, post, comb, gamma, norm_eps)
    r = (_cpu_post if x.device.type == "cpu" else _post)(x, residual, post, comb)
    collapsed = (r.float() * pre.unsqueeze(-1)).sum(1).to(x.dtype)
    return r, _norm(collapsed, gamma, norm_eps)


def fused_mhc(x, residual, pre, post, comb, projection, scale, base, gamma,
              norm_eps=NORM_EPS, hc_eps=HC_EPS, iterations=ITERS):
    return torch.ops.lxr_mhc910.mixes(x, residual, pre, post, comb, projection,
                                     scale, base, gamma, norm_eps, hc_eps, iterations, True)


def split_mhc(x, residual, pre, post, comb, projection, scale, base, gamma,
              norm_eps=NORM_EPS, hc_eps=HC_EPS, iterations=ITERS):
    r, y = torch.ops.lxr_mhc910.post_collapse(x, residual, pre, post, comb, gamma, norm_eps)
    return torch.ops.lxr_mhc910.mixes(y, r, pre, post, comb, projection,
                                     scale, base, gamma, norm_eps, hc_eps, iterations, False)


class Overlap:
    """A per-forward side stream. finish() is mandatory before reading the mixes.

    Call step, then consume y in attention or MoE on the current stream. The
    next step joins before reading pre, post and comb. Call finish before
    Engram, tail or any other side consumer. Captures use fixed input shapes.
    """
    def __init__(self, native=False):
        self.stream = torch.npu.Stream()
        self._pending = None
        self.native = native

    def finish(self):
        if self._pending is not None:
            torch.npu.current_stream().wait_stream(self.stream)
            self._pending = None

    def step(self,x,residual,pre,post,comb,projection,scale,base,gamma,
             norm_eps=NORM_EPS,hc_eps=HC_EPS,iterations=ITERS):
        self.finish()
        r,y = torch.ops.lxr_mhc910.post_collapse(x,residual,pre,post,comb,gamma,norm_eps)
        self.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.stream):
            if self.native:
                _,p,c,a = _pre(r,projection,scale,base,pre,norm_eps,hc_eps,iterations)
            else:
                _,_,p,c,a = torch.ops.lxr_mhc910.mixes(y,r,pre,post,comb,projection,scale,base,gamma,
                                                     norm_eps,hc_eps,iterations,False)
        self._pending = (r,pre,projection,scale,base,p,c,a)
        return r,y,p,c,a
