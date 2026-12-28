"""Decode-only preparation for one resident row and a fixed five-token draft."""
from copy import copy

import torch
import triton
import triton.language as tl


@triton.jit
def _input6(done, history, sample, draft, ids, pos, lens, padding, starts, lookback,
            WIDTH: tl.constexpr):
    # Rejection can advance the row by any number from 1 to 6. The count
    # resident on the device is authoritative, even with async scheduling.
    base = tl.load(done)
    j = tl.arange(0, 8)
    d = tl.load(draft+tl.maximum(j-1, 0), j<6, other=0)
    tl.store(ids+j, tl.where(j == 0, tl.load(sample), d), j<6)
    tl.store(pos+j, base+j, j<6)
    tl.store(lens, base+6)
    tl.store(padding+j, tl.full((8,), 0, tl.int1), j<6)
    tl.store(starts+j, tl.where(j == 0, 0, 6), j<WIDTH)
    p = base-1-j
    token = tl.load(history+tl.maximum(p, 0), (p>=0) & (j<3), other=-1)
    tl.store(lookback+j, token, j<3)


def outputs(b):
    return b.input_ids, b.positions, b.seq_lens, b.is_padding, b.query_start_loc


def constants(b):
    return (b.idx_mapping, b.expanded_idx_mapping, b.expanded_local_pos,
            b.cu_num_logits, b.logits_indices)


class Front:
    """Use a fresh template on the first ordinary T6 of every request."""
    def __init__(self, r, batch):
        from vllm.config import CUDAGraphMode
        from vllm_ascend.worker.v2.model_runner import update_cos_sin
        from vllm_ascend.ops.triton import engram_lookback
        m, s = r.model_state, r.req_states
        if (not r._can_skip_spec_cpu_length_sync() or r.adaptive_verification is not None
                or r.pcp_manager is not None or r.dcp_size != 1 or r.max_num_reqs != 1
                or r.model_config.rswa_window is not None or r._is_diffusion_gemma
                or m.num_new_sampled_tokens_per_step != 1 or m.lookback_token_ids.shape != (1,3)
                or s.draft_tokens.shape != (1,5) or s.last_sampled_tokens.numel() != 1
                or s.all_token_ids.gpu.stride(-1) != 1 or not s.draft_tokens.is_contiguous()
                or not m.lookback_token_ids.is_contiguous()):
            raise RuntimeError('Expected one synchronous local DSpark T6 row')
        self.full = CUDAGraphMode.FULL
        self.update_rope = update_cos_sin
        self.module = engram_lookback
        self.gather = self.module._gather_lookback_kernel
        self.native = r.prepare_inputs
        self.engram = m.prepare_engram_inputs
        self.r, self.m, self.s = r, m, s
        self.batch = batch
        self.reset(False)
        batch.stats.update(front=0, warmed=0, history=0, audited=0)

    def reset(self, enabled):
        self.request = self.template = self.active = None
        self.r.prepare_inputs = self.prepare if enabled else self.native
        self.m.prepare_engram_inputs = self.publish if enabled else self.engram

    def prepare(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        sched, req, desc = scheduler_output, batch_req_state, batch_desc
        r, s, m = self.r, self.s, self.m
        self.active = None
        if (req.has_prefill or len(req.req_ids) != 1 or req.num_tokens != 6
                or desc.num_tokens != 6 or desc.num_reqs not in (None, 1)
                or desc.cg_mode != self.full or req.num_draft_tokens_np is None
                or req.num_draft_tokens_np[0] != 5 or req.idx_mapping_np[0] != 0
                or req.num_scheduled_tokens[0] != 6 or num_active_loras
                or sched.has_structured_output_requests or m.kvpp_is_dummy_run
                or req.num_computed_prefill_tokens_np[0] < req.prefill_len_np[0]):
            self.request = self.template = None
            return self.native(sched, req, desc, num_active_loras)
        if self.template is None or self.request != req.req_ids[0]:
            b = self.native(sched, req, desc, num_active_loras)
            if (b.num_reqs_after_padding != 1 or b.num_tokens_after_padding != 6
                    or b.num_draft_tokens != 5 or b.is_dummy or b.has_prefill
                    or r.input_buffers.query_start_loc.numel() not in (2, 3)
                    or any(x is None or not x.is_contiguous() for x in outputs(b))
                    or tuple(x.numel() for x in outputs(b)) != (6,6,1,6,2)):
                raise RuntimeError('Unsupported T6 template')
            self.request = req.req_ids[0]
            self.template = copy(b)
            self.batch.stats['warmed'] += 1
            return b

        check = self.batch.check
        if check:
            ref = self.native(sched, req, desc, num_active_loras)
            expected = [x.clone() for x in outputs(ref)+constants(ref)]
        else:
            r._check_finegrained_tp_graph_step(desc.cg_mode)
            r._update_seq_lens_cpu(sched, req)
            r.eplb.set_batch_phase(False)

        b = copy(self.template)
        b.req_ids = req.req_ids
        b.idx_mapping_np = req.idx_mapping_np
        b.num_scheduled_tokens = req.num_scheduled_tokens
        b.num_draft_tokens_per_req = req.num_draft_tokens_np
        b.num_computed_tokens_np = s.num_computed_tokens_np[req.idx_mapping_np]
        b.prefill_len_np = req.prefill_len_np
        b.num_computed_prefill_tokens_np = req.num_computed_prefill_tokens_np
        b.max_seq_len_np = req.max_seq_len_np
        b.is_prefilling_np = req.is_prefilling_np
        b.prefill_runs_as_decode_np = req.prefill_runs_as_decode_np
        b.decode_graph_eligible = req.decode_graph_eligible
        b.seq_lens_cpu_upper_bound = torch.from_numpy(b.num_computed_tokens_np+req.num_scheduled_tokens)
        r._lx_upper = int(b.seq_lens_cpu_upper_bound[0])
        if check:
            for x in outputs(b):
                x.fill_(True if x.dtype == torch.bool else -777)
            m.lookback_token_ids.fill_(-777)
        cu = r.input_buffers.query_start_loc
        if not check and getattr(self.batch, 'packet_active', False):
            self.batch.packet.run(b)
        else:
            _input6[(1,)](s.num_computed_tokens.gpu, s.all_token_ids.gpu, s.last_sampled_tokens,
                          s.draft_tokens, b.input_ids, b.positions, b.seq_lens, b.is_padding,
                          cu, m.lookback_token_ids, cu.numel())
        if check:
            for i, (x, y) in enumerate(zip(outputs(b)+constants(b), expected)):
                if x.dtype != y.dtype or not torch.equal(x, y):
                    raise RuntimeError(('T6 input mismatch', i))
            if b.attn_state != ref.attn_state or not torch.equal(
                    b.seq_lens_cpu_upper_bound, ref.seq_lens_cpu_upper_bound):
                raise RuntimeError('T6 CPU state mismatch')
            self.batch.stats['audited'] += 1
        self.update_rope(b.positions)
        self.active = b
        self.batch.stats['front'] += 1
        return b

    def publish(self, input_batch, req_states):
        if self.active is None or input_batch is not self.active:
            return self.engram(input_batch, req_states)
        if (self.module._gather_lookback_kernel is not self.gather or self.m.pcp_context is not None
                or req_states is not self.s or self.m.kvpp_is_dummy_run):
            raise RuntimeError('Changed T6 Engram history source')
        self.active = None
        before = self.batch.stats['history']
        # Keep the existing graph-input / host-offload branch and publication.
        # Only its request-local gather is already covered by the fused kernel.
        self.module._gather_lookback_kernel = self
        try:
            result = self.engram(input_batch, req_states)
        finally:
            self.module._gather_lookback_kernel = self.gather
        if self.batch.stats['history'] != before+1:
            raise RuntimeError('Missing T6 Engram history')
        if hasattr(self.batch,'lookup') and self.batch.lookup.enabled:
            self.batch.lookup.mark(input_batch)
        return result

    def __getitem__(self, grid):
        if grid != (1,):
            raise RuntimeError('Invalid T6 lookback grid')
        return self.use_history

    def use_history(self, window, mapping, done, ids, stride, n, **kw):
        if (window is not self.m.lookback_token_ids or done is not self.s.num_computed_tokens.gpu
                or ids is not self.s.all_token_ids.gpu or mapping is not self.template.idx_mapping
                or stride != ids.stride(0) or n != 1 or kw.get('DEPTH') != 3):
            raise RuntimeError('Invalid T6 lookback binding')
        if self.batch.check:
            saved = window.clone()
            self.gather[(1,)](window, mapping, done, ids, stride, n, **kw)
            if not torch.equal(saved, window):
                raise RuntimeError('T6 lookback mismatch')
        self.batch.stats['history'] += 1
