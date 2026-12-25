"""A3 INT8 index K and FP16 scale writes for the six-row QLI decode.

Install separately after kv910. The original projection, key RMSNorm, rotary
and dynamic quantization remain untouched. Only replace the one-scalar scatter.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _put_scale(Cache, XY, Values, PS: tl.constexpr, RS: tl.constexpr, XS: tl.constexpr,
               VS: tl.constexpr, PAGES: tl.constexpr, BLOCK: tl.constexpr):
    # A single program serializes adjacent 2-byte stores. Neighboring scale
    # slots can share a cache line, unlike 128-byte K or 1024-byte KV writes.
    for i in range(6):
        page = tl.load(XY + i * XS)
        off = tl.load(XY + i * XS + 1)
        if (page >= 0) & (page < PAGES) & (off >= 0) & (off < BLOCK):
            value = tl.load(Values + i * VS)
            tl.store(Cache + page.to(tl.int64) * PS + off * RS, value)


def can_write(cache, slots, x):
    return (x.shape == (6, 1) and x.dtype == torch.float16 and cache.dtype == torch.float16 and
            cache.ndim == 4 and cache.shape[-2:] == (1, 1) and slots.ndim == 2 and
            slots.size(0) >= 6 and slots.size(1) == 2 and slots.stride(1) == 1 and
            slots.dtype in (torch.int32, torch.int64))


def write(cache, slots, x):
    _put_scale[(1,)](cache, slots, x, cache.stride(0), cache.stride(1), slots.stride(0),
                    x.stride(0), cache.size(0), cache.size(1))


def install():
    from vllm_ascend.models.deepseek_v41 import indexer
    old = indexer.scatter_cache_sk
    if getattr(old, "_lx_index_store", False):
        return
    seen = set()

    def scatter(cache, slot_mapping, values):
        if not can_write(cache, slot_mapping, values):
            return old(cache, slot_mapping, values)
        shape = (cache.size(1), cache.stride(0))
        if shape not in seen and not torch.npu.is_current_stream_capturing():
            seen.add(shape)
            print("LX_INDEX scale", shape, flush=True)
        return write(cache, slot_mapping, values)

    scatter._lx_index_store = True
    indexer.scatter_cache_sk = scatter


def validate(d):
    from bench_attention import capture, timed
    for block in (64, 128):
        for dt in (torch.int32, torch.int64):
            base = torch.randn((5, 2, block, 1, 1), dtype=torch.float16)
            all_buf = base.to(d)
            cache = all_buf[:, 1]
            slots = torch.zeros((6, 2), dtype=dt, device=d)
            x = torch.zeros((6, 1), dtype=torch.float16, device=d)
            assert can_write(cache, slots, x)
            g, _ = capture(lambda: write(cache, slots, x))
            for cpu in ([[2, 62], [2, 63], [-1, -1], [3, 0], [3, 1], [3, 2]],
                        [[4, 0], [4, 1], [4, 2], [4, 3], [4, 4], [4, 5]],
                        [[0, 1], [5, 0], [4, block], [1, 4], [-1, 0], [2, -1]]):
                values = torch.randn(6, 1, dtype=torch.float16)
                for i, (p, j) in enumerate(cpu):
                    if 0 <= p < cache.size(0) and 0 <= j < block:
                        base[p, 1, j, 0, 0] = values[i, 0]
                all_buf.copy_(base)
                # Poison legal target rows to ensure the writes actually run.
                target = base.clone()
                for p, j in cpu:
                    if 0 <= p < cache.size(0) and 0 <= j < block:
                        target[p, 1, j, 0, 0] = 0
                all_buf.copy_(target)
                slots.copy_(torch.tensor(cpu, dtype=dt))
                x.copy_(values)
                for _ in range(10):
                    g.replay()
                assert torch.equal(all_buf.cpu(), base), (block, dt, cpu)
            print("PASS scale graph", block, dt, flush=True)
            if dt == torch.int32:
                slots.copy_(torch.tensor([[2, i + 1] for i in range(6)], dtype=dt))
                timed(f"index.scale.{block}", lambda: write(cache, slots, x))


if __name__ == "__main__":
    import torch_npu
    torch.npu.set_device(0)
    with torch.inference_mode():
        validate("npu:0")
