"""Paired SIO transport for the 0.35 dummy shard probe only.

All IPC handles stay inside the two local workers. No checkpoint or eight-rank
path may select this probe. Each participating boundary owns one persistent
inbox until the last replay and the host progress check have completed.
"""
import ctypes as c

import torch
import torch.distributed as dist

SIZE = 40 * 1024 * 1024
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
