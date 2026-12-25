"""Optional A3 QLI execution following vLLM Ascend V4.1's indexer.

Use full_indexer=True to measure the complete indexer side path. This switch
is independent of projection layout and only needed to audit the shortcut.
"""
import torch


class QLI:
    def __init__(self):
        from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
        from vllm_ascend.ops.triton.quantize_indexer_query import quantize_indexer_query
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
        init_device_properties_triton()
        self.quant = quantize_indexer_query
        self.post = prepare_indexer_indices

    def prepare(self, p, step):
        step.qli = {}
        for ratio in (1, 2):
            meta = step.native[ratio]
            args = dict(cu_seqlens_q=p.starts[6], seqused_k=meta["seqused_cmp_kv"],
                        cmp_residual_k=meta["cmp_residual_kv"], max_seqlen_q=6,
                        layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=ratio)
            desc = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                32, 1, 128, 512, 2, batch_size=1, max_seqlen_k=p.max_len // ratio, **args)
            step.qli[ratio] = args, desc

    def project(self, layer, qr, x, step):
        p = layer.plan
        q = p.qmm(qr, layer.iq).view(-1, 32, 128)
        q, qs = self.quant(p.rotary(q, step.rope[True]))
        w = (p.mm(x, layer.iw).float() * (1 / 64)).half()
        step.iquery = (q, qs, w)

    def select(self, layer, step):
        p, ratio = layer.plan, layer.ratio
        mode = 1 if layer.layer_id == 20 else 2 if layer.layer_id > 20 else 3
        key, ks = p.index_kv[layer.src]
        key = key.view(-1, 128 // ratio, 1, 128)
        ks = ks.view(*key.shape[:-1])
        q, qs, w = step.iquery
        args, desc = step.qli[ratio]
        if mode == 2:
            desc = torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata(
                32, 1, 128, 512, 2, candidate_block_length=step.cand_len, batch_size=1,
                max_seqlen_k=p.max_len // ratio, **args)
        selected, _, cand, length = torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            q, key, w, qs, ks, 512, 2, block_table=p.bt, metadata=desc,
            candidate_topk_index=step.candidates if mode == 2 else None,
            candidate_block_length=step.cand_len if mode == 2 else None,
            candidate_mode=mode, candidate_topk_blocks=2048, candidate_block_size=8, **args)
        if mode == 1:
            step.candidates, step.cand_len = cand, length
        compact = self.post(selected.squeeze(1), step.positions, ratio)
        step.native[ratio]["cmp_sparse_indices"] = compact.unsqueeze(1)
        return compact
