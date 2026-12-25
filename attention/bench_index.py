"""One-device A3 indexer audit. --cpu runs only the pure-PyTorch logic."""
from __future__ import annotations

import argparse
import json

import torch

from candidate910 import chronological, query_fixture, verify


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data)), flush=True)


def probe(d, length, kind, *, bench=False):
    from bench_attention import timed

    k, scale, source, consumer = query_fixture(length, kind)
    pages = (length + 127) // 128
    key = torch.zeros(pages, 128, 1, 128, dtype=torch.int8, device=d)
    key.view(-1, 128)[:length].copy_(k)
    scales = torch.zeros(pages, 128, 1, dtype=torch.float16, device=d)
    scales.view(-1, 1)[:length].copy_(scale)
    a = tuple(t.to(d) for t in source)
    b = tuple(t.to(d) for t in consumer)
    pos = torch.arange(length - 6, length)
    bt = torch.arange(pages, device=d, dtype=torch.int32).unsqueeze(0)
    common = dict(cu_seqlens_q=torch.tensor([0, 6], device=d, dtype=torch.int32),
                  seqused_k=torch.tensor([length], device=d, dtype=torch.int32), cmp_residual_k=None,
                  max_seqlen_q=6, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1)
    meta = dict(batch_size=1, max_seqlen_k=length, **common)
    ops = torch.ops._C_ascend
    dense = ops.npu_quant_lightning_indexer_v2_metadata(32, 1, 128, 512, 2, **meta)

    def run(q, mode, desc, ids=None, lengths=None):
        return ops.npu_quant_lightning_indexer_v3(
            q[0], key, q[2], q[1], scales, 512, 2, block_table=bt, metadata=desc,
            candidate_topk_index=ids, candidate_block_length=lengths, candidate_mode=mode,
            candidate_topk_blocks=2048, candidate_block_size=8, **common)

    produced, _, cand, lens = run(a, 1, dense)
    counts = (pos + 8) // 8
    assert torch.equal(lens.cpu().long().reshape(-1), counts), (lens.cpu(), counts)
    cand_cpu = cand.cpu().reshape(6, -1)
    for i, count in enumerate(counts):
        good = torch.equal(cand_cpu[i, :count].sort().values, torch.arange(count, dtype=torch.int32))
        assert good and (cand_cpu[i, count:] == -1).all(), (kind, length, i, count)
    sparse = ops.npu_quant_sparse_lightning_indexer_metadata(
        32, 1, 128, 512, 2, candidate_block_length=lens, **meta)
    actual = run(b, 2, sparse, cand, lens)[0]
    source_dense = run(a, 3, dense)[0]
    consumer_dense = run(b, 3, dense)[0]

    def ids(t):
        return chronological(t.cpu().reshape(6, -1), pos, 1)[0]
    expected = ids(consumer_dense)
    native = ids(actual)
    missing = [int((~torch.isin(row, other)).sum()) for row, other in zip(expected, native)]
    emit("compare", length=length, case=kind, cand_full=True,
         first_source_blocks=cand_cpu[-1, :5].tolist(), source_neq=int((ids(produced) != ids(source_dense)).sum()),
         consumer_missing=missing,
         native_last=[int(native[-1, 0]), int(native[-1, -1])],
         dense_last=[int(expected[-1, 0]), int(expected[-1, -1])])
    if kind == "independent":
        assert torch.equal(expected[-1], torch.arange(1016, 1528, dtype=torch.int32))
    if not bench:
        return

    def chain(use_dense):
        _, _, ids, lengths = run(a, 3 if use_dense else 1, dense)
        for _ in range(4):
            if use_dense:
                y = run(b, 3, dense)
            else:
                y = run(b, 2, sparse, ids, lengths)
        return y[0]

    # Same metadata already built on both paths. Excludes postprocess.
    for mode in (False, True):
        timed(f"C1x5.{length}." + ("dense" if mode else "native"), lambda: chain(mode),
              depth=2, count=7, replays=5)


def prep(d, bench=True):
    from bench_attention import timed
    from index_kernels910 import query128, ordered
    from vllm_ascend.ops.triton.quantize_indexer_query import quantize_indexer_query
    from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
    from attention910 import _rope_table

    table = _rope_table(8192, True).to(d)
    q = torch.randn(6, 32, 128, device=d, dtype=torch.bfloat16)
    head = torch.randn(6, 32, device=d, dtype=torch.bfloat16)
    sel = torch.randint(-30, 8300, (6, 512), device=d, dtype=torch.int32)
    for first in (0, 510, 1020, 1530, 8186):
        q.normal_()
        q[0, 0].zero_()
        pos = torch.arange(first, first + 6, device=d, dtype=torch.int64)
        c, s = (z[first:first + 6].view(6, 1, 1, 64) for z in table[:2].unbind())

        def rotate(q):
            torch.ops._C_ascend.inplace_partial_rotary_mul(q.view(6, 1, 32, 128), c, s,
                                                           "interleave", [64, 128])
            return q

        rotated = rotate(q.clone())
        ref = (*quantize_indexer_query(rotated), (head.float() * (1.0 / 64)).half())
        for rope in (False, True):
            actual = query128(q if rope else rotated, head, c, s, rope)
            mismatch = [int((u != v).sum()) for u, v in zip(ref, actual)]
            emit("prologue", start=first, rope=rope, neq=mismatch)
        for r in (1, 2):
            lengths = torch.empty(6, 1, device=d, dtype=torch.int32)
            expected = torch.empty_like(lengths)
            a = prepare_indexer_indices(sel, pos, r, lengths_output=expected)
            b = ordered(sel, pos, r, lengths=lengths)
            assert torch.equal(a, b) and torch.equal(lengths, expected), ("sorted", first, r)
            if (first + 6) // r <= 512:
                direct = ordered(None, pos, r, lengths=lengths)
                count = ((pos.cpu() + 1) // r).unsqueeze(1)
                idx = torch.arange(512, dtype=torch.int32)
                assert torch.equal(direct.cpu(), torch.where(idx < count, idx, -1))
                assert torch.equal(lengths.cpu().long(), count)
        emit("ordered", start=first, exact=True)

    if not bench:
        return
    timed("index.sort.native", lambda: prepare_indexer_indices(sel, pos, 1))
    timed("index.sort.short", lambda: ordered(sel, pos, 1))
    timed("index.epilogue.native", lambda: (quantize_indexer_query(rotate(q)), (head.float() / 64).half()))
    timed("index.epilogue.quant", lambda: query128(rotate(q), head, c, s, False))
    timed("index.epilogue.fused", lambda: query128(q, head, c, s, True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cases", default="proof,audit,prep,bench")
    args = ap.parse_args()
    if args.cpu:
        verify()
        return
    import torch_npu
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(2)
    torch.manual_seed(1214)
    assert enable_custom_op() or hasattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v3")
    init_device_properties_triton()
    for case in args.cases.split(","):
        if case == "proof":
            for kind in ("same", "independent", "boundary_tie"):
                probe(args.device, 1536, kind)
        elif case == "audit":
            for n in (512, 513, 1024, 1025, 1536, 2049, 2560, 2561, 4096, 8191, 8192):
                for kind in ("random", "repeated"):
                    probe(args.device, n, kind)
        elif case == "prep":
            prep(args.device)
        elif case == "bench":
            for n in (1024, 2048, 4096, 8192):
                probe(args.device, n, "random", bench=True)
        else:
            raise ValueError(case)
    torch.npu.synchronize()
    print("DONE")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
