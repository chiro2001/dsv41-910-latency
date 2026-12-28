"""Synchronous TP8 T6 lookup for the two slotless 3-head Engram partitions."""

import torch
import triton
import triton.language as tl
from vllm.distributed import tensor_model_parallel_all_gather
from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, SCALE_GROUP
from vllm_ascend.ops.triton.engram_lookup import _decode_e8m0


@triton.jit
def _look(
    tokens,
    pos,
    hist,
    mapping,
    factors,
    primes,
    offsets,
    mask,
    hashes,
    rows,
    codes0,
    codes1,
    scales0,
    scales1,
    PAD: tl.constexpr,
    VOC: tl.constexpr,
    IMG: tl.constexpr,
    IMG_PAD: tl.constexpr,
    START: tl.constexpr,
    V0: tl.constexpr,
    E0: tl.constexpr,
    O0: tl.constexpr,
    V1: tl.constexpr,
    E1: tl.constexpr,
    O1: tl.constexpr,
    CHUNK: tl.constexpr,
    QUANT: tl.constexpr,
    MX: tl.constexpr,
    GROUP: tl.constexpr,
):
    i = tl.program_id(0)
    layer = i // 18
    t = (i // 3) % 6
    head = (i % 3) + START
    num = head // 8 + 2
    blocked = tl.load(pos + t) < 0
    value = tl.full((), 0, tl.int64)
    for shift in tl.static_range(4):
        j = t - shift
        raw = tl.where(j >= 0, tl.load(tokens + tl.maximum(j, 0)), tl.load(hist + tl.maximum(-1 - j, 0)))
        inactive = (raw == IMG) | (raw == IMG_PAD)
        if shift == 0:  # noqa: SIM102 - keep the compile-time test separate
            if (i < 18) & ((i % 3) == 0):
                tl.store(mask + t, ~inactive)
        known = (raw >= 0) & (raw < VOC)
        source = tl.load(mapping + tl.where(known, raw, 0))
        source = tl.where(known, source, PAD)
        blocked = blocked | (tl.load(pos + t) < shift) | (known & inactive) | (source == -1)
        x = tl.where(blocked, PAD, source).to(tl.int64)
        value = value ^ tl.where(shift < num, x * tl.load(factors + layer * 4 + shift), 0)
    key = layer * 24 + head
    index = value % tl.load(primes + key) + tl.load(offsets + key)
    tl.store(hashes + i, index)
    start = tl.where(layer == 0, V0, V1)
    end = tl.where(layer == 0, E0, E1)
    offset = tl.where(layer == 0, O0, O1)
    valid = (index >= start) & (index < end)
    local_row = tl.where(valid, index - start, 0) + offset
    chunk = local_row // CHUNK
    local = local_row % CHUNK
    # An inactive layer may have fewer chunks. Both operands of tl.where
    # are evaluated, so always read a valid pointer in each table.
    cp = tl.where(
        layer == 0,
        tl.load(codes0 + tl.where(layer == 0, chunk, 0)),
        tl.load(codes1 + tl.where(layer == 1, chunk, 0)),
    )
    if MX:
        codes = cp.to(tl.pointer_type(tl.float8e4nv))
    elif QUANT:
        codes = cp.to(tl.pointer_type(tl.int8))
    else:
        codes = cp.to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, 256)
    v = tl.load(codes + local * 256 + col).to(tl.float32)
    if QUANT:
        sp = tl.where(
            layer == 0,
            tl.load(scales0 + tl.where(layer == 0, chunk, 0)),
            tl.load(scales1 + tl.where(layer == 1, chunk, 0)),
        )
        if MX:
            scales = sp.to(tl.pointer_type(tl.uint8))
            groups = tl.arange(0, 256 // GROUP)
            scale = _decode_e8m0(tl.load(scales + local * (256 // GROUP) + groups))
            v = tl.reshape(tl.reshape(v, (256 // GROUP, GROUP)) * scale[:, None], (256,))
        else:
            scales = sp.to(tl.pointer_type(tl.float32))
            v = v * tl.load(scales + local * (256 // GROUP) + col // GROUP)
    tl.store(rows + i * 256 + col, tl.where(valid, v, 0.0).to(tl.bfloat16))


@triton.jit
def _publish_pair(src, a, b):
    # [rank, layer, token, 3, 256] -> two token-major rows.
    lane = tl.program_id(0)
    t = lane // 4
    r = lane % 4
    i = tl.arange(0, 2048)
    org = ((r * 2 + i // 768) * 12 + t) * 768 + i % 768
    dest = (t * 4 + r) * 1536 + i
    x = tl.load(src + org, i < 1536, other=0.0)
    y = tl.load(src + org + 6 * 768, i < 1536, other=0.0)
    tl.store(a + dest, x, i < 1536)
    tl.store(b + dest, y, i < 1536)


class Lookup:
    """Keep publication in the runner's original hook and on the model stream."""

    def __init__(self, front):
        self.front = front
        self.state = m = front.m
        self.native = m.prepare_engram
        self.pending = None
        self.key = None
        self.sub = front.r.model.language_model.model
        self.h = self.sub.engram_hash
        if (
            m._engram_graph_inputs is not None
            or self.sub._engram_use_packed_wkv
            or self.sub._engram_overlap_enabled
            or self.h.use_slot_cache
            or m.rope_state is not None
        ):
            raise RuntimeError("Expected synchronous slotless host Engram")
        front.batch.stats.update(lookups=0, lookup_checks=0)

    def reset(self, enabled):
        if self.pending is not None:
            raise RuntimeError("Unconsumed T6 lookup")
        self.enabled = enabled
        self.state.prepare_engram = self.run if enabled else self.native

    def mark(self, b):
        if self.pending is not None or not self.state.has_pending_engram:
            raise RuntimeError("Invalid T6 Engram phase")
        self.pending = b

    def bind(self, b):
        h, sub = self.h, self.sub
        self.layers = tuple(sub.local_engram_layer_ids)
        self.tables = tabs = tuple(sub.layers[j].engram.embed_tokens for j in self.layers)
        if len(tabs) != 2 or any(
            t.tp_size != 8
            or t.dp_size != 1
            or t.dim != 256
            or t.part_n_hash_cols != 3
            or t.n_hash_cols != 24
            or t._codes_uva is None
            for t in tabs
        ):
            raise RuntimeError("Expected two 3-head host Engram tables under TP8")
        a, z = tabs
        if (
            a.head_start != z.head_start
            or a.head_start not in range(0, 24, 3)
            or h.multipliers.shape != (2, 4)
            or h.primes.shape != (2, 3, 8)
            or h.offsets.numel() != 48
            or any(not x.is_contiguous() for x in (h.multipliers, h.primes, h.offsets, h.token_map))
        ):
            raise RuntimeError("Unexpected T6 hash layout")
        kind = a._codes_uva.tensor.dtype
        quant = a._scales_uva is not None
        mx = kind == torch.float8_e4m3fn
        allowed = (torch.int8, torch.float8_e4m3fn) if quant else (torch.bfloat16,)
        if kind not in allowed:
            raise RuntimeError("Unexpected T6 host code type")
        for t in tabs:
            c, w = t._codes_uva, t._scales_uva
            rows = t.vocab_end_idx - t.vocab_start_idx
            offset = getattr(c, "row_offset", 0)
            if (
                c.tensor.dtype != kind
                or c.tensor.ndim != 2
                or c.tensor.shape[-1] != 256
                or c.tensor.shape[0] < rows
                or not c.tensor.is_contiguous()
                or (w is not None) != quant
                or not c.ptrs.is_contiguous()
                or offset < 0
                or rows <= 0
                or offset + rows > c.ptrs.numel() * CHUNK_ROWS
                or (
                    quant
                    and (
                        w.ptrs.numel() != c.ptrs.numel()
                        or not w.ptrs.is_contiguous()
                        or w.tensor.dtype != (torch.uint8 if mx else torch.float32)
                        or w.tensor.ndim != 2
                        or w.tensor.shape[0] < rows
                        or not w.tensor.is_contiguous()
                        or w.tensor.shape[-1] != 256 // SCALE_GROUP
                    )
                )
            ):
                raise RuntimeError("Unexpected T6 host mapping")
        self.buffers, self.mask = sub._get_engram_input_buffers()
        self.dests = tuple(self.buffers[i][:6] for i in self.layers)
        if (
            any(
                t.shape != (6, 6144) or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in self.dests
            )
            or self.mask.dtype != torch.bool
            or not self.mask.is_contiguous()
        ):
            raise RuntimeError("Unexpected T6 lookup destinations")
        self.out = {"engram_lookups": self.buffers, "engram_mask": self.mask}
        self.img = sub.config.image_token_id
        self.pad = getattr(sub.config, "image_pad_token_id", self.img + 1)
        self.hashes = torch.empty((2, 6, 3), device=b.input_ids.device, dtype=torch.int32)
        self.rows = torch.empty((2, 6, 3, 256), device=b.input_ids.device, dtype=torch.bfloat16)
        self.args = (
            b.input_ids,
            b.positions,
            self.state.lookback_token_ids,
            h.token_map,
            h.multipliers,
            h.primes,
            h.offsets,
            self.mask,
            self.hashes,
            self.rows,
            a._codes_uva.ptrs,
            z._codes_uva.ptrs,
            a._scales_uva.ptrs if quant else None,
            z._scales_uva.ptrs if quant else None,
            h.pad_id,
            h.token_map.numel(),
            self.img,
            self.pad,
            a.head_start,
            a.vocab_start_idx,
            a.vocab_end_idx,
            getattr(a._codes_uva, "row_offset", 0),
            z.vocab_start_idx,
            z.vocab_end_idx,
            getattr(z._codes_uva, "row_offset", 0),
            CHUNK_ROWS,
            quant,
            mx,
            SCALE_GROUP,
        )
        self.key = tuple(x.data_ptr() for x in self.args[:3])
        print("T6_LOOKUP", self.layers, a.head_start, kind, quant, flush=True)

    def run(self):
        if self.pending is None:
            return self.native()
        b, self.pending = self.pending, None
        m, batch = self.state, self.front.batch
        req = m._engram_inputs
        if self.key is None:
            if not batch.check:
                raise RuntimeError("Expected audited T6 lookup")
            self.bind(b)
        if (
            req is None
            or req["padded_tokens"] != 6
            or req["force_dummy"]
            or req["token_indices"] is not None
            or req["cg_mode"] != self.front.full
            or tuple(req[k].data_ptr() for k in ("input_ids", "positions", "lookback_token_ids")) != self.key
            or req["query_start_loc"].numel() != 2
            or torch.npu.is_current_stream_capturing()
        ):
            raise RuntimeError("Changed T6 lookup source")
        if batch.check:
            expected = self.native()
            if (
                set(expected) != set(self.out)
                or expected["engram_mask"].data_ptr() != self.mask.data_ptr()
                or any(
                    expected["engram_lookups"][k].data_ptr() != self.buffers[k].data_ptr()
                    for k in self.layers
                )
            ):
                raise RuntimeError("Changed T6 lookup publication")
            saved = [t.clone() for t in self.dests]
            mask = self.mask[:6].clone()

            def dead(x):
                return (x == self.img) | (x == self.pad)

            hist = m.lookback_token_ids
            ids = self.h(b.input_ids, b.positions, b.query_start_loc, dead(b.input_ids), hist, dead(hist))
            j = self.tables[0].head_start
            ref = ids[:, :, j : j + 3].permute(1, 0, 2)
            for dest in self.dests:
                dest.fill_(-777)
            self.mask[:6].logical_not_()
            self.hashes.fill_(-1)
        _look[(36,)](*self.args, num_warps=4)
        merged = tensor_model_parallel_all_gather(self.rows, dim=0)
        if merged.shape != (16, 6, 3, 256) or not merged.is_contiguous():
            raise RuntimeError("Unexpected T6 lookup gather layout")
        _publish_pair[(24,)](merged, *self.dests)
        if batch.check:
            if not torch.equal(self.hashes, ref) or not torch.equal(self.mask[:6], mask):
                raise RuntimeError("T6 Engram hash or mask mismatch")
            for i, (x, y) in enumerate(zip(self.dests, saved)):
                if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                    raise RuntimeError(("T6 Engram rows mismatch", i))
            batch.stats["lookup_checks"] += 1
        batch.stats["lookups"] += 1
        m._engram_inputs = None
        return self.out.copy()
