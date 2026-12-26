"""Paired SIO transport for the 0.35 dummy shard probe only.

All IPC handles stay inside the two local workers. No checkpoint or eight-rank
path may select this probe. Each participating boundary owns one persistent
inbox until the last replay and the host progress check have completed.
"""
from collections import Counter
import ctypes as c
import os
from pathlib import Path

import torch
import torch.distributed as dist

SLOT = 128 * 1024
SIZE = 12 * 1024 * 1024
SIGNAL = 65536
COUNT = 73728
SIO = 0x20


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class Window:
    def __init__(self, group):
        self.group = group
        self.rank = dist.get_rank(group)
        self.rt = c.CDLL('libascendcl.so')
        self.local = c.c_void_p()
        self.remote = c.c_void_p()
        self.key = c.create_string_buffer(128)

    def acl(self, name, *args):
        rc = getattr(self.rt, name)(*args)
        if rc:
            raise RuntimeError(f'{name} returned {rc}')

    def exchange(self, value):
        # Only fixed-size CPU tensors on the two local ranks. Never log keys.
        parts = [torch.empty_like(value) for _ in range(2)]
        dist.all_gather(parts, value, group=self.group)
        return parts[1 - self.rank]

    def open(self):
        require(dist.get_world_size(self.group) == torch.npu.device_count() == 2,
                'Select exactly two local DIEs')
        require(self.rank == torch.npu.current_device(), 'Unexpected rank mapping')
        require(torch.npu.get_device_name(self.rank) == 'Ascend910_9382', 'Unverified SoC')
        topo = c.c_uint64()
        self.acl('aclrtGetDevicesTopo', self.rank, 1 - self.rank, c.byref(topo))
        require(topo.value & SIO, 'The two devices must be SIO peers on one A3')
        pid = c.c_int32()
        self.acl('aclrtDeviceGetBareTgid', c.byref(pid))
        other = self.exchange(torch.tensor([pid.value], device='cpu', dtype=torch.int32))
        partner = c.c_int32(other.item())
        require(partner.value > 0 and pid.value != partner.value, 'Expected distinct processes')
        size = c.c_size_t(SIZE)
        # ACL_MEM_MALLOC_HUGE_FIRST_P2P, default IPC export with PID validation.
        self.acl('aclrtMalloc', c.byref(self.local), size, 3)
        self.acl('aclrtIpcMemGetExportKey', self.local, size, self.key, c.c_size_t(128), c.c_uint64(0))
        self.acl('aclrtIpcMemSetAttr', self.key, 0, c.c_uint64(0))  # SIO
        self.acl('aclrtIpcMemSetImportPid', self.key, c.byref(partner), c.c_size_t(1))
        token = torch.tensor(list(self.key.raw), device='cpu', dtype=torch.uint8)
        self.peer_key = c.create_string_buffer(bytes(self.exchange(token).tolist()))
        self.acl('aclrtIpcMemImportByKey', c.byref(self.remote), self.peer_key, c.c_uint64(1))
        require(self.local.value and self.remote.value, 'IPC mapping failed')
        self.acl('aclrtMemset', self.local, size, 0, size)
        dist.barrier(group=self.group)

    def release(self):
        # Each importer must finish before either exporter tears down the mapping.
        dist.barrier(group=self.group)
        self.acl('aclrtIpcMemClose', self.peer_key)
        dist.barrier(group=self.group)
        self.acl('aclrtIpcMemClose', self.key)
        self.acl('aclrtFree', self.local)

    def progress(self, slots):
        torch.npu.synchronize()
        dist.barrier(group=self.group)
        data = torch.empty(SIZE // 4, device='cpu', dtype=torch.int32)
        self.acl('aclrtMemcpy', c.c_void_p(data.data_ptr()), c.c_size_t(SIZE),
                 self.local, c.c_size_t(SIZE), 2)
        rows = data.view(-1, SLOT // 4)
        phases = []
        for i, t in slots.values():
            a = rows[i, COUNT // 4::32][:5*t]
            b = rows[i, SIGNAL // 4::32][:5*t]
            require(torch.equal(a, b) and a.min() > 0 and a.min() == a.max(),
                    f'Incomplete peer exchange at slot {i}')
            phases.append(int(a[0]))
        return phases


class Boundary:
    def __init__(self, group):
        self.window = Window(group)
        self.slots = {}
        self.links = {}
        self.pending = None
        self.mlp = None
        self.captured = Counter()

    def attach(self, runner, layer_type):
        for model, t, count in [(runner.model, 6, 40), (runner.speculator.model, 5, 3)]:
            layers = [m for m in model.modules() if isinstance(m, layer_type)]
            require(len(layers) == count, 'Unexpected layer count')
            for m in layers:
                require(hasattr(m, '_lx_boundary_gate'), 'No gate projection')
                self.slots[id(m)] = (len(self.slots), t)
            for prev, nxt in zip(layers, layers[1:]):
                # Exclude Engram and the final FFN in each graph.
                if hasattr(nxt, '_lx_boundary_qa'):
                    owner = id(nxt.self_attn)
                    self.links[id(prev)] = owner
                    self.slots[owner] = (len(self.slots), t)
        require(len(self.slots) == 82 and len(self.links) == 39, 'Unexpected graph layout')
        require(len(self.slots) * SLOT <= SIZE, 'Insufficient SIO memory')
        torch.ops.load_library(str(Path(__file__).parent / 'sio/build/pair.so'))
        self.window.open()

    def projection(self, owner, value):
        require(self.pending is None, 'Unconsumed Wo_B')
        self.pending = ('projection', value, owner)

    def after_wo(self, x):
        if self.pending is None:
            return False
        stage, y, owner = self.pending
        require(stage == 'projection' and y.data_ptr() == x.data_ptr(), 'Unexpected TP reduce')
        self.pending = ('partial', x, owner)
        return True

    def begin_mlp(self, layer):
        require(self.mlp is None, 'Unconsumed expert result')
        if id(layer) in self.links:
            self.mlp = (self.links[id(layer)], None)

    def after_experts(self, x, args, kwargs):
        if self.mlp is None:
            return False
        owner, value = self.mlp
        require(value is None and not args and not kwargs.get('async_op', False)
                and kwargs.get('op', dist.ReduceOp.SUM) == dist.ReduceOp.SUM,
                'Expected one synchronous EP sum')
        require(x.dtype == torch.bfloat16 and x.is_contiguous() and
                x.shape == (self.slots[owner][1], 5120), 'Unexpected expert tensor')
        self.mlp = (owner, x)
        return True

    def end_mlp(self, layer, y):
        if self.mlp is not None:
            owner, x = self.mlp
            require(x is not None and self.links[id(layer)] == owner and x.data_ptr() == y.data_ptr(),
                    'Expert output changed after the reduction point')
        else:
            require(id(layer) not in self.links, 'Missing expert output')

    def boundary(self, layer, inputs, packed, ws):
        x = inputs[0]
        if ws is None:
            require(self.pending is not None, 'Missing Wo_B reduction')
            stage, y, owner = self.pending
            require(stage == 'partial' and owner is layer.self_attn and x.shape == y.shape,
                    'Mismatched Wo_B consumer')
            # The vLLM attention op copies the returned projection into an output
            # buffer. Keep the original partial alive until its actual consumer.
            inputs[0] = y
            key = id(layer)
            self.pending = None
        else:
            require(self.mlp is not None, 'Missing EP reduction')
            key, y = self.mlp
            require(id(layer.self_attn) == key and y.data_ptr() == x.data_ptr(),
                    'Mismatched expert consumer')
            self.mlp = None
        idx, t = self.slots[key]
        require(x.size(0) == t, 'Unexpected token count')
        self.captured[idx] += 1
        return torch.ops.lxr_ipc.step(inputs, packed, ws, self.window.local.value + SLOT*idx,
                                      self.window.remote.value + SLOT*idx)

    def finish(self):
        try:
            phases = self.window.progress(self.slots)
            require(self.pending is self.mlp is None, 'Unconsumed reduction')
            require(all(self.captured[i] == (3 if t == 6 else 1) for i,t in self.slots.values()),
                    'Missing capture')
            return dict(rank=self.window.rank, phases=phases, captures=sum(self.captured.values()))
        finally:
            self.window.release()


def install():
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    import boundary910
    import shard910
    import wo910

    require(os.getenv('LX_SHARD8') == '1' and dist.get_world_size() == 2 and
            get_current_vllm_config().load_config.load_format == 'dummy' and
            os.getenv('LX_EP_OVERLAP') == '1' and boundary910._piece and
            boundary910._dual_mode is None, 'Only compatible with the dummy overlap-ep probe')
    original = NPUModelRunner.load_model

    def load(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        peer = Boundary(get_tp_group().cpu_group)
        peer.attach(runner, DeepseekV41DecoderLayer)
        wo910._sio = shard910._sio = boundary910._sio = peer
        return result
    NPUModelRunner.load_model = load
