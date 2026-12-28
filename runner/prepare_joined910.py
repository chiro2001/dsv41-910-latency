"""Replay T6 inputs, live block tables and fused attention metadata together.

The number of blocks rotates through vLLM's UVA (or explicit-copy) buffer
pool. Capturing only the first pointer is incorrect even for a single row.
"""
from copy import copy

import torch

from prepare_input910 import _input6, outputs


class Joined:
    captures_graph = True

    def __init__(self, r, batch):
        self.r = r
        self.batch = batch
        self.native = r.prepare_attn
        self.table = r.block_tables
        self.graphs = {}
        self.index = None
        self.pending = None
        self.limit = self.table.num_blocks.pool.max_concurrency
        if (self.table.max_num_reqs != 1 or self.table.cp_size != 1
                or self.table.num_kv_cache_groups != 13 or self.limit < 1):
            raise RuntimeError('Expected one local T6 table row per group')
        batch.stats.update(replays=0, captures=0, table_checks=0)

    def reset(self, enabled):
        if self.pending is not None:
            raise RuntimeError('Unconsumed T6 metadata')
        self.r.prepare_attn = self.tables if enabled else self.native

    def tables(self, input_batch):
        if self.pending is None:
            return self.native(input_batch)
        if input_batch is not self.pending[0] or self.batch.check:
            raise RuntimeError('Unexpected T6 table consumer')
        # gather_block_tables normally tracks the shared scratch row on CPU.
        self.table._num_dirty_rows = 1
        return self.pending[1]

    def args(self, b):
        r, t = self.r, self.table
        if r.block_tables is not t or t._num_dirty_rows not in (0, 1):
            raise RuntimeError('Changed T6 table owner')
        s = r.req_states
        cu = r.input_buffers.query_start_loc
        inputs = (s.num_computed_tokens.gpu, s.all_token_ids.gpu, s.last_sampled_tokens,
                  s.draft_tokens, b.input_ids, b.positions, b.seq_lens, b.is_padding, cu,
                  r.model_state.lookback_token_ids)
        # A different H2D allocation may hold the same row index on each
        # request. Front admits only request row zero. Keep a private zero
        # for the two gather kernels; external consumers retain their mapping.
        if b.idx_mapping.numel() != 1 or b.idx_mapping_np[0] != 0:
            raise RuntimeError('T6 gather requires row zero')
        if self.index is None:
            if not self.batch.check:
                raise RuntimeError('T6 mapping not initialized')
            self.index = torch.zeros_like(b.idx_mapping)
        if b.idx_mapping.dtype != self.index.dtype or b.idx_mapping.shape != self.index.shape:
            raise RuntimeError('T6 mapping shape changed')
        tensors = (*inputs, self.index, b.query_start_loc, t.block_table_ptrs,
                   t.input_block_table_ptrs, t.block_table_strides, t.sliding_window_reach,
                   t.block_sizes_tensor, t.slot_mapping_enabled, t.dcp_sharded, t.slot_mappings,
                   *t.input_block_tables)
        return inputs, tensors

    def run(self, b, verifying=False):
        if self.pending is not None or verifying != self.batch.check or self.batch.graph is None:
            raise RuntimeError('Invalid T6 replay state')
        inputs, tensors = self.args(b)
        counts = self.table.num_blocks.gpu
        key = counts.data_ptr()
        signature = tuple(x.data_ptr() for x in tensors)
        if key not in self.graphs:
            if not verifying or len(self.graphs) >= self.limit:
                raise RuntimeError(('Unaudited T6 block count buffer', len(self.graphs), self.limit))
            gather = copy(b)
            gather.idx_mapping = self.index
            graph = torch.npu.NPUGraph()
            stream = torch.npu.Stream()
            torch.npu.current_stream().synchronize()
            with torch.npu.graph(graph, stream=stream):
                _input6[(1,)](*inputs, inputs[8].numel())
                tables = self.native(gather)
                self.batch.graph.replay()
            self.graphs[key] = (graph, tables, signature, counts, tensors, stream)
            self.batch.stats['captures'] += 1
            print('T6_JOINED_CAPTURE', len(self.graphs), self.limit, flush=True)
        graph, tables, bound, old, _, _ = self.graphs[key]
        if (signature != bound or counts.dtype != old.dtype or counts.shape != old.shape
                or counts.stride() != old.stride()):
            raise RuntimeError(('T6 input or block bindings moved', [i for i,(x,y) in enumerate(zip(signature,bound)) if x != y]))
        graph.replay()
        if not verifying:
            self.batch.stats['replays'] += 1
            self.pending = b, tables
        return tables

    def consume(self, b):
        if self.pending is None or self.pending[0] is not b:
            raise RuntimeError('Missing T6 preparation replay')
        self.pending = None

    def verify(self, b, tables, slots, poison):
        # The front-end and native gather have already run for this step.
        # Check the replay against their results, including PAD slots, even
        # when live context crosses a page or a sliding-window boundary.
        t = self.table
        views = (*outputs(b), self.r.model_state.lookback_token_ids, t.slot_mappings, *tables)
        expected = [x.clone() for x in views]
        # During the first audit only, visit every existing count buffer.
        # Retire all readers before the pool advances and return it to its
        # original slot with the same live counts. Never rotate while timing.
        prime = self.captures_graph and not self.graphs
        pool = t.num_blocks
        origin = pool.gpu
        if prime:
            if getattr(t, '_num_blocks_dirty', False):
                raise RuntimeError('T6 counts not flushed before preparation')
            torch.npu.synchronize()
            counts = origin.clone()
            torch.npu.synchronize()
        for _ in range(self.limit if prime else 1):
            if prime:
                # v0.35 suppresses uploads of clean rows. Re-submit the
                # current, unchanged row to visit the next slot only here.
                if hasattr(t, '_num_blocks_dirty'):
                    t._num_blocks_dirty = True
                pool.copy_to_uva()
                if not torch.equal(pool.gpu, counts):
                    raise RuntimeError('T6 block count upload changed values')
            for x in views[:7]:
                x.fill_(True if x.dtype == torch.bool else -777)
            for idx, x in enumerate(tables):
                count = int(pool.np[idx, 0])
                if not 0 <= count <= x.shape[1]:
                    raise RuntimeError(('Invalid T6 table size', idx, count))
                x[:, :count].fill_(-777)
            poison()
            new_tables, new_slots = self.run(b, verifying=True)
            if (len(new_tables) != len(tables) or new_slots.data_ptr() != slots.data_ptr()
                    or any(x.data_ptr()!=y.data_ptr() for x,y in zip(new_tables,tables))):
                raise RuntimeError('Changed T6 gather destinations')
            for i,(x,ref) in enumerate(zip(views,expected)):
                if not torch.equal(x,ref):
                    raise RuntimeError(('T6 input or table mismatch', i, x.shape, int((x!=ref).sum())))
            if prime:
                torch.npu.synchronize()
        if prime and (len(self.graphs) != self.limit or pool.gpu.data_ptr() != origin.data_ptr()
                      or getattr(t, '_num_blocks_dirty', False)):
            raise RuntimeError('Incomplete T6 block count pool audit')
        self.batch.stats['replays'] += 1
        self.batch.stats['table_checks'] += 1
