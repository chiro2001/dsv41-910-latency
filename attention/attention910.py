"""DeepSeek V4.1 Flash 1214 short, single-request attention.

Run AttentionPlan.prepare once per step *inside* the graph. Share the same plan
across all layers of one request. Forward inputs are already RMS-normalized by
the decoder. Tensor-parallel output needs one external sum after wo_b.
Only T=6 verification and T=5 noncausal draft, with end <= max_len <= 512.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

BF16 = torch.bfloat16
F32 = torch.float32
I32 = torch.int32
EPS = 1e-20
HIDDEN, Q_LO, HEAD, ROPE, O_LO = 5120, 1280, 512, 64, 1024
SCALE = HEAD ** -0.5
WINDOW, TOPK, PAGE, RING = 128, 512, 128, 32


def source_of(layer):
    if not 0 <= layer < 43:
        raise ValueError("layer must be 0..42")
    if layer < 2 or layer >= 40:
        return 0, None
    if layer < 20:
        return 2, 2 + 6 * ((layer - 2) // 6)
    return 1, 20


def _round_up(n, multiple):
    return (n + multiple - 1) // multiple * multiple


def _rope_table(n, yarn):
    base = 160000 if yarn else 10000
    freq = 1.0 / base ** (torch.arange(0, ROPE, 2, dtype=F32, device="cpu") / ROPE)
    if yarn:
        def correction(rot):
            return ROPE * math.log(65536 / (2 * math.pi * rot)) / (2 * math.log(base))
        low, high = math.floor(correction(32)), math.ceil(correction(1))
        mix = 1 - ((torch.arange(32, device="cpu") - low) / (high - low)).clamp(0, 1)
        freq = (freq / 16) * (1 - mix) + freq * mix
    phase = (torch.arange(n, dtype=F32, device="cpu")[:, None] * freq).repeat_interleave(2, -1)
    return torch.stack([phase.cos(), phase.sin(), -phase.sin()], dim=0)


def _rope_at(table, pos):
    cs = torch.index_select(table, 1, pos)
    return tuple(x.view(-1, 1, 1, ROPE) for x in cs.unbind(0))


def _enable_custom_ops():
    if hasattr(torch.ops._C_ascend, "inplace_partial_rotary_mul"):
        return
    from vllm_ascend.utils import enable_custom_op
    if not enable_custom_op():
        raise RuntimeError("Need installed vLLM Ascend extension, or select backend='dense', custom=False")


@dataclass
class Step:
    positions: torch.Tensor
    slots: torch.Tensor
    draft: bool
    rope: dict
    masks: dict
    native: dict
    pair_read: torch.Tensor | None = None
    pair_write: torch.Tensor | None = None
    pair_slots: torch.Tensor | None = None
    pair_rope: tuple | None = None


class AttentionPlan:
    """Static device tables and per-request compressed KV shared across layers."""
    def __init__(self, device, max_len=512, tp=1, *, backend="auto", keep_index=False,
                 custom=None, nz=True, strict_c2=True, wo_a="tbmm", wo_b="nd",
                 rank=0, seed=1214, fused_qnorm=False, scale_dtype=BF16, full_indexer=False, fast=False,
                 separate_quant=False, cache_metadata=False):
        if not 6 <= max_len <= TOPK:
            raise ValueError("Require 6 <= max_len <= 512 for complete selection")
        if tp not in (1, 2, 4, 8):
            raise ValueError("tp must divide both 64 heads and 8 groups")
        if not 0 <= rank < tp:
            raise ValueError("Expected 0 <= rank < tp")
        self.rank, self.seed, self.fused_qnorm, self.scale_dtype = rank, seed, fused_qnorm, scale_dtype
        self.npu = str(device).startswith("npu") or isinstance(device, int)
        if self.npu:
            global torch_npu
            import torch_npu
        self.custom = self.npu if custom is None else custom
        if self.custom:
            _enable_custom_ops()
        self.device = torch.device("npu", device) if isinstance(device, int) else torch.device(device)
        self.backend = ("smla" if self.custom else "dense") if backend == "auto" else backend
        if self.backend not in ("smla", "dense") or (self.backend == "smla" and not self.custom):
            raise ValueError("smla backend requires Ascend custom ops")
        self.max_len, self.tp, self.heads, self.groups = max_len, tp, 64 // tp, 8 // tp
        self.keep_index, self.nz, self.strict_c2 = keep_index or full_indexer, self.npu and nz, strict_c2
        self.full_indexer = full_indexer
        self.fast = None
        if fast:
            if not self.npu:
                raise ValueError("fast=True requires Ascend Triton")
            if __package__:
                from . import triton910
            else:
                import triton910
            self.fast = triton910
        if full_indexer:
            if self.backend != "smla":
                raise ValueError("Native QLI comparison requires backend='smla'")
            if __package__:
                from .qli910 import QLI
            else:
                from qli910 import QLI
            self.qli = QLI()
        self.separate_quant = separate_quant
        self.wo_a, self.wo_b = wo_a, wo_b
        if wo_a == "cube" or wo_b == "cube":
            if __package__:
                from .cube910 import small_m
            else:
                from cube910 import small_m
            self.small_m = small_m
        self.swa_cap = _round_up(max_len, PAGE) if self.backend == "smla" else min(144, _round_up(max_len, 16))
        self.comp_cap = {0: 0, **{r: _round_up(max_len // r, PAGE // r if self.backend == "smla" else 16)
                                 for r in (1, 2)}}
        self.long_kv, self.index_kv = {}, {}
        for src in (2, 8, 14, 20):
            cap = self.comp_cap[source_of(src)[0]]
            self.long_kv[src] = torch.zeros(cap, HEAD, dtype=BF16, device=self.device)
            if self.keep_index:
                self.index_kv[src] = (torch.zeros(cap, 128, dtype=torch.int8, device=self.device),
                                      torch.zeros(cap, 1, dtype=torch.float16, device=self.device))
        self.tables = {y: _rope_table(max_len, y).to(self.device) for y in (False, True)}
        self.offsets = torch.arange(6, dtype=I32, device=self.device)
        self.starts = {r: torch.tensor([0, r], dtype=I32, device=self.device) for r in (5, 6)}
        p = torch.arange(max_len, dtype=I32, device="cpu")[:, None]
        # Every six-token start has fixed write/read offsets. Keep all
        # coordinates in one small table so graph replay uses a single gather.
        six = torch.arange(6, dtype=I32, device="cpu")
        three = torch.arange(3, dtype=I32, device="cpu")
        pairs = p // 2 + three
        self.geometry = torch.cat([(p + six) % RING, (p // 2 * 2 + six) % RING, pairs, 2 * pairs,
                                   (p + six) % self.swa_cap, p + 6, (p + 6) // 2, p % 2, p + 5], 1).to(self.device)
        self.metadata_cache = None
        if self.backend == "smla":
            self.bt = torch.arange(self.swa_cap // PAGE, dtype=I32, device=self.device)[None, :]
            cols = torch.arange(TOPK, dtype=I32, device="cpu")
            self.selected = {r: torch.where(cols < (p + 1) // r, cols, -1).unsqueeze(1).to(self.device)
                             for r in (1, 2)}
            dstart = (p - WINDOW).clamp_min(0)
            dpos = dstart + cols[:256]
            self.didx = torch.where(dpos < p + 5, dpos, -1)[:, None].expand(-1, 5, -1).contiguous().to(self.device)
            self.dlen = (p + 5 - dstart).expand(-1, 5).contiguous().to(self.device)
        else:
            cols = torch.arange(self.swa_cap, dtype=I32, device="cpu")
            self.bias = {}
            for r in (0, 1, 2):
                # Physical ring has room for every key in the union of 6 windows.
                visible = ((p - cols) % self.swa_cap) < (p + 1).clamp_max(WINDOW)
                if r:
                    comp = torch.arange(self.comp_cap[r], dtype=I32, device="cpu") < (p + 1) // r
                    visible = torch.cat((visible, comp), dim=1)
                self.bias[r] = torch.where(visible, 0.0, -torch.inf).unsqueeze(1).to(self.device)
            vis = ((p + 4 - cols) % self.swa_cap) < (p + 5).clamp_max(133)
            self.bias["draft"] = torch.where(vis, 0.0, -torch.inf).unsqueeze(1).to(self.device)

        if cache_metadata and self.backend == "smla":
            self._precompute_metadata()

    def _precompute_metadata(self):
        # Metadata depends on lengths, heads and mask policy. No KV pointers
        # enter the metadata op. Materialize once per supported graph start.
        plans = {}
        for draft, width in ((False, 6), (True, 5)):
            table = []
            for start in range(self.max_len - width + 1):
                geo = self.geometry[start]
                pos = self.offsets[:width] + start
                args = self._smla_inputs(pos, draft, geo)
                table.append(torch.stack([spec["metadata"] for spec in args.values()]))
            plans[draft] = torch.stack(table)
        self.metadata_cache = plans

    def _smla_inputs(self, p, draft, geometry):
        t = p.numel()
        seq = geometry[27:28] if draft else geometry[24:25]
        d_idx = d_len = None
        if draft:
            d_idx = self.didx.index_select(0, p[:1]).view(t, 1, 256)
            d_len = self.dlen.index_select(0, p[:1]).view(t, 1)
        descriptions = None
        if self.metadata_cache is not None:
            descriptions = self.metadata_cache[draft].index_select(0, p[:1]).squeeze(0)
        plans = {}
        for r in ((0,) if draft else (0, 1, 2)):
            comp = None if r == 0 else (seq if r == 1 else geometry[25:26])
            residual = geometry[26:27] if r == 2 else None
            common = dict(cu_seqlens_q=self.starts[t], seqused_ori_kv=seq, seqused_cmp_kv=comp,
                          cmp_residual_kv=residual, ori_topk_length=d_len, cmp_ratio=r,
                          ori_mask_mode=0 if draft else 4, cmp_mask_mode=3 if r else 0,
                          ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND")
            meta = descriptions[r] if descriptions is not None else torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
                self.heads, 1, HEAD, batch_size=1, max_seqlen_q=t, max_seqlen_ori_kv=self.max_len,
                max_seqlen_cmp_kv=(self.max_len // r if r else 0), ori_topk=256 if draft else 0,
                cmp_topk=TOPK if r else 0, has_ori_kv=True, has_cmp_kv=bool(r), **common)
            plans[r] = dict(**common, metadata=meta, ori_block_table=self.bt,
                            cmp_block_table=self.bt if r else None,
                            ori_sparse_indices=d_idx,
                            cmp_sparse_indices=self.selected[r].index_select(0, p) if r and not self.full_indexer else None,
                            softmax_scale=SCALE, topk_value_mode=1, return_softmax_lse=False)
        return plans

    def prepare(self, positions, draft=False):
        """positions are contiguous, device-resident, zero-based and in range."""
        p = positions.reshape(-1).to(I32)
        if p.numel() != (5 if draft else 6):
            raise ValueError("Expected 6 target positions or 5 draft positions")
        geo = self.geometry.index_select(0, p[:1]).flatten()
        rope = {False: _rope_at(self.tables[False], p)}
        masks, native = {}, {}
        if self.backend == "smla":
            native = self._smla_inputs(p, draft, geo)
        elif draft:
            masks[0] = self.bias["draft"].index_select(0, p[:1])
        else:
            masks = {r: self.bias[r].index_select(0, p) for r in (0, 1, 2)}
        slots = (p if self.backend == "smla" else geo[18:18 + p.numel()]).view(-1, 1)
        step = Step(p, slots, draft, rope, masks, native)
        if not draft:
            if self.full_indexer:
                self.qli.prepare(self, step)
            rope[True] = _rope_at(self.tables[True], p)
            step.pair_write = geo[:6].view(-1, 1)
            step.pair_read = geo[6:12]
            step.pair_slots = geo[12:15].view(-1, 1)
            step.pair_rope = _rope_at(self.tables[True], geo[15:18])
        return step

    def rms(self, x, gamma):
        if self.npu:
            return torch_npu.npu_rms_norm(x, gamma, epsilon=EPS)[0]
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + EPS) * gamma.float()).to(BF16)

    def rotary(self, x, rope, inverse=False):
        cos, sin, neg = rope
        width = x.shape[-1]
        y = x.view(x.shape[0], 1, -1, width)
        s = neg if inverse else sin
        if self.custom:
            torch.ops._C_ascend.inplace_partial_rotary_mul(y, cos, s, "interleave", [width - ROPE, width])
        else:
            src = y[..., -ROPE:].float()
            if self.npu:
                val = torch_npu.npu_rotary_mul(src.contiguous(), cos, s, rotary_mode="interleave")
            else:
                rot = torch.stack((-src[..., 1::2], src[..., ::2]), -1).flatten(-2)
                val = src * cos + rot * s
            y[..., -ROPE:].copy_(val)
        return x

    def scatter(self, cache, slots, vals):
        if self.npu:
            torch_npu.npu_scatter_nd_update_(cache, slots, vals)
        else:
            cache.index_copy_(0, slots.view(-1).long(), vals)

    def pack(self, out_in):
        if self.nz == "nk" or (self.nz == "auto" and out_in.shape[1] == HIDDEN):
            return torch_npu.npu_format_cast(out_in.contiguous(), 29).t()
        if self.nz:
            return torch_npu.npu_format_cast(out_in.t().contiguous(), 29)
        return out_in.t()

    def quant(self, x):
        if self.npu:
            return torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        scales = (x.float().abs().amax(-1) / 127).clamp_min(1e-20)
        return (x.float() / scales[:, None]).round().clamp(-127, 127).to(torch.int8), scales

    def qmm(self, quantized, weight):
        xi, xs = quantized
        wi, ws = weight
        if self.npu:
            return torch_npu.npu_quant_matmul(xi, wi, ws, pertoken_scale=xs, output_dtype=BF16)
        return ((xi.float() @ wi.float()) * xs[:, None] * ws).to(BF16)

    def mm(self, x, wt):
        # CPU fallback emulates BF16 Cube GEMM with FP32 accumulation.
        return (x @ wt) if self.npu else (x.float() @ wt.float()).bfloat16()

    def mm32(self, x, wt):
        if self.npu:
            return torch.mm(x, wt, out_dtype=F32)
        return x.float() @ wt.float()


class Attention910:
    """A single 1214 layer with independent dummy weights and writable KV state."""
    def __init__(self, plan: AttentionPlan, layer_id: int):
        self.plan, self.layer_id = plan, layer_id
        self.ratio, self.src = source_of(layer_id)
        self.draft = layer_id >= 40
        d, groups = plan.device, plan.groups

        # Identical source projections across TP ranks. Head, sink and output
        # parameters get distinct local draws without changing the global RNG.
        rng = torch.Generator(device=d).manual_seed(plan.seed + layer_id * 16)
        local = torch.Generator(device=d).manual_seed(plan.seed + layer_id * 16 + 1 + plan.rank)

        def ones(size):
            return torch.ones(size, dtype=BF16, device=d)

        def weight8(n, k, gen=rng):
            w = torch.randint(-64, 65, (n, k), dtype=torch.int8, device=d, generator=gen)
            s = torch.full((n,), (3.0 / k)**0.5 / 64, device=d, dtype=plan.scale_dtype)
            return w, s

        def weight(*shape, dtype=BF16, gen=rng):
            return torch.empty(*shape, device=d, dtype=dtype).normal_(0, shape[-1]**-0.5, generator=gen)

        w, scale = weight8(Q_LO + HEAD, HIDDEN)
        self.qkv = plan.pack(w), scale
        if self.draft:
            self.context_wkv = w[Q_LO:].clone(), scale[Q_LO:].clone()
        w, scale = weight8(plan.heads * HEAD, Q_LO, local)
        self.qb = plan.pack(w), scale
        self.q_gamma, self.kv_gamma = ones(Q_LO), ones(HEAD)
        self.sink = torch.empty(plan.heads, dtype=F32, device=d).uniform_(-1, 1, generator=local)
        self.oa = weight(groups, O_LO, 4096, gen=local).transpose(1, 2)
        if plan.wo_a in ("tbmm", "tbmm_nz", "bmm"):
            self.oa = self.oa.contiguous()
            if plan.wo_a == "tbmm_nz" and plan.npu:
                self.oa = torch_npu.npu_format_cast(self.oa, 29)
        elif plan.wo_a not in ("bmm_t", "cube"):
            raise ValueError("wo_a must be tbmm, tbmm_nz, bmm, bmm_t or cube")
        self.ob = weight(HIDDEN, groups * O_LO, gen=local).t()
        if plan.wo_b == "nd":
            self.ob = self.ob.contiguous()
        elif plan.wo_b == "nz" and plan.npu:
            self.ob = torch_npu.npu_format_cast(self.ob.t().contiguous(), 29).t()
        elif plan.wo_b not in ("nd_t", "nz", "cube"):
            raise ValueError("wo_b must be nd, nd_t, nz or cube")
        # The six private overflow rows absorb invalid draft-context writes.
        self.cache = torch.zeros(plan.swa_cap + (6 if self.draft else 0), HEAD, device=d, dtype=BF16)
        self.swa = self.cache[:plan.swa_cap]
        self.long = plan.long_kv.get(self.src)
        if self.src == layer_id:
            self.comp_gamma = ones(HEAD)
            if self.ratio == 2:
                self.fc = weight(2 * HEAD, HIDDEN, dtype=F32 if plan.strict_c2 else BF16).t()
                self.ring = torch.zeros(RING, 2 * HEAD, device=d, dtype=F32)
            else:
                self.fc = weight(HEAD, HIDDEN).t()
            if plan.keep_index:
                self.index_w = weight(128, HEAD).t()
                self.index_gamma = ones(128)
        self.index_source = layer_id in (2, 8, 14, 20, 24, 28, 32, 36)
        if plan.full_indexer and self.index_source:
            iw, iscale = weight8(32 * 128, Q_LO)
            self.iq = plan.pack(iw), iscale
            self.iw = weight(32, HIDDEN).t()

    def project(self, x, step):
        p = self.plan
        rope = step.rope[bool(self.ratio)]
        packed = p.qmm(p.quant(x), self.qkv)
        if p.fast:
            qr = p.fast.split_norm(packed, self.q_gamma, self.kv_gamma, rope, self.swa, step.slots, p.separate_quant)
        else:
            qa, kv = packed.split((Q_LO, HEAD), dim=-1)
            if p.custom and p.fused_qnorm:
                qr = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(qa.contiguous(), self.q_gamma, epsilon=EPS)
            else:
                qr = p.quant(p.rms(qa.contiguous(), self.q_gamma))
        q = p.qmm(qr, self.qb).view(-1, p.heads, HEAD)
        if not p.fast:
            kv = p.rms(kv.contiguous(), self.kv_gamma)
            p.scatter(self.swa, step.slots, p.rotary(kv, rope))
        if p.full_indexer and self.index_source:
            p.qli.project(self, qr, x, step)
        return p.rotary(q, rope)

    def publish(self, x, step):
        p = self.plan
        if self.ratio == 1:
            z, slots, rope = p.mm(x, self.fc), step.positions.view(-1, 1), step.rope[True]
        else:
            # Fixed T=6 completes exactly three pairs. A start on an odd token
            # consumes one cached predecessor and leaves the last even token.
            projected = (x.float() @ self.fc) if p.strict_c2 else p.mm32(x, self.fc)
            if p.fast and not p.keep_index:
                p.fast.publish_c2(projected, self.comp_gamma, self.ring, self.long, step)
                return
            p.scatter(self.ring, step.pair_write, projected)
            ab = self.ring.index_select(0, step.pair_read).view(3, 2, 2, HEAD)
            value, score = ab.unbind(2)
            z = (score.softmax(1) * value).sum(1).to(BF16)
            slots, rope = step.pair_slots, step.pair_rope
        if p.fast and not p.keep_index:
            p.fast.publish_c1(z, self.comp_gamma, rope, self.long, slots)
            return
        self._store_long(z, slots, rope)

    def _store_long(self, z, slots, rope):
        p = self.plan
        latent = p.rms(z, self.comp_gamma)
        if p.keep_index:
            key = p.rms(p.mm(latent, self.index_w), self.index_gamma)
            key8, scale = p.quant(p.rotary(key, rope))
            key_cache, scale_cache = p.index_kv[self.src]
            p.scatter(key_cache, slots, key8)
            p.scatter(scale_cache, slots, scale.to(torch.float16).view(-1, 1))
        p.scatter(self.long, slots, p.rotary(latent, rope))

    def prefill_kv(self, x):
        """Populate history from this layer's normalized prefix states.

        x[0] corresponds to absolute position 0. For draft layers supply
        main_norm(main_proj(aux_states)). This helper only builds KV state.
        It neither computes prefix activations nor participates in decode.
        """
        p, length = self.plan, x.shape[0]
        if not 0 <= length <= p.max_len or x.shape != (length, HIDDEN) or x.dtype != BF16:
            raise ValueError("Expected a BF16 prefix with shape [P,5120], 0 <= P <= max_len")
        if length == 0:
            return
        positions = torch.arange(length, dtype=I32, device=p.device)
        # Reuse the packed projection without creating a second WKV weight.
        begin = max(0, length - p.swa_cap)
        raw = p.qmm(p.quant(x[begin:]), self.qkv)[:, Q_LO:].contiguous()
        slots = (positions[begin:] % p.swa_cap).view(-1, 1)
        kv = p.rms(raw, self.kv_gamma)
        rope = _rope_at(p.tables[bool(self.ratio)], positions[begin:])
        p.scatter(self.swa, slots, p.rotary(kv, rope))
        if self.src != self.layer_id:
            return
        if self.ratio == 2:
            projected = (x.float() @ self.fc) if p.strict_c2 else p.mm32(x, self.fc)
            ring_start = max(0, length - RING)
            p.scatter(self.ring, (positions[ring_start:] % RING).view(-1, 1), projected[ring_start:])
            if length < 2:
                return
            value, score = projected[:length // 2 * 2].view(-1, 2, 2, HEAD).unbind(2)
            z = (value * score.softmax(1)).sum(1).to(BF16)
        else:
            z = p.mm(x, self.fc)
        positions = positions[:z.shape[0]]
        self._store_long(z, positions.view(-1, 1), _rope_at(p.tables[True], positions * self.ratio))

    def attend(self, q, step):
        p = self.plan
        if p.backend == "smla":
            return torch.ops._C_ascend.npu_sparse_flash_mla(
                q, ori_kv=self.swa.view(-1, PAGE, 1, HEAD),
                cmp_kv=self.long.view(-1, PAGE // self.ratio, 1, HEAD) if self.ratio else None,
                sinks=self.sink, **step.native[self.ratio])[0]
        # All queries share one key/value matrix, with different masks per row.
        kv = self.swa if not self.ratio else torch.cat((self.swa, self.long), 0)
        scores = p.mm32(q.flatten(0, 1), kv.t()).view(q.shape[0], p.heads, -1)
        if p.fast:
            probs = p.fast.sink_softmax(scores, step.masks[self.ratio], self.sink)
            return p.mm(probs, kv).view_as(q)
        scores = scores.mul_(SCALE).add_(step.masks[self.ratio])
        sink = self.sink.view(1, p.heads, 1).expand(q.shape[0], -1, -1)
        probs = torch.cat((scores, sink), -1).softmax(-1)[..., :-1].to(BF16)
        return p.mm(probs.flatten(0, 1), kv).view_as(q)

    def output(self, attention, step):
        p = self.plan
        z = p.rotary(attention, step.rope[bool(self.ratio)], inverse=True)
        z = z.view(-1, p.groups, 4096)
        if p.npu and p.wo_a in ("tbmm", "tbmm_nz"):
            a = torch_npu.npu_transpose_batchmatmul(z, self.oa, perm_x1=(1, 0, 2),
                                                     perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
        elif p.npu and p.wo_a == "cube":
            a = p.small_m(z, self.oa, 64, 512)
        elif p.npu:
            a = torch.bmm(z.transpose(0, 1), self.oa).transpose(0, 1)
        else:
            a = torch.bmm(z.float().transpose(0, 1), self.oa.float()).transpose(0, 1).bfloat16()
        if p.npu and p.wo_b == "cube":
            return p.small_m(a.reshape(z.shape[0], 1, -1), self.ob.unsqueeze(0), 128, 256)[:, 0]
        return p.mm(a.reshape(z.shape[0], -1), self.ob)

    def __call__(self, x, step):
        if step.draft != self.draft or x.shape != (step.positions.numel(), HIDDEN) or x.dtype != BF16:
            raise ValueError("Need BF16 [T,5120] and matching target/draft step")
        q = self.project(x, step)
        if self.src == self.layer_id:
            self.publish(x, step)
        if self.plan.full_indexer and self.index_source:
            self.plan.qli.select(self, step)
        return self.output(self.attend(q, step), step)


class DraftContext:
    """Compute shared draft-context projections after main_proj and main_norm."""
    def __init__(self, layers):
        self.layers = tuple(layers)
        if [a.layer_id for a in self.layers] != [40, 41, 42]:
            raise ValueError("Expected three draft layers in order")
        self.plan = self.layers[0].plan
        if any(a.plan is not self.plan for a in self.layers):
            raise ValueError("Draft layers must share a plan")
        w, s = zip(*(a.context_wkv for a in self.layers))
        self.wkv = self.plan.pack(torch.cat(w)), torch.cat(s)

    def __call__(self, x, positions):
        """1..6 rows. Negative positions discard unaccepted rows safely."""
        p = self.plan
        pos = positions.reshape(-1).to(I32)
        if not 1 <= pos.numel() <= 6 or x.shape != (pos.numel(), HIDDEN):
            raise ValueError("Need 1..6 rows of draft context and matching positions")
        rope = _rope_at(p.tables[False], pos.clamp_min(0))
        slots = pos if p.backend == "smla" else pos % p.swa_cap
        slots = torch.where(pos >= 0, slots, p.offsets[:pos.numel()] + p.swa_cap).view(-1, 1)
        packed = p.qmm(p.quant(x), self.wkv)
        if p.fast:
            for i, layer in enumerate(self.layers):
                p.fast.publish_c1(packed, layer.kv_gamma, rope, layer.cache, slots, offset=i * HEAD)
            return
        packed = packed.view(-1, 3, HEAD).transpose(0, 1).contiguous()
        for layer, z in zip(self.layers, packed.unbind()):
            kv = p.rotary(p.rms(z, layer.kv_gamma), rope)
            p.scatter(layer.cache, slots, kv)
