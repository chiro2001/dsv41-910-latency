"""Test fused inverse RoPE against the two-kernel output."""
from shortkv import check
import tprun,torch


if __name__=='__main__':
    tprun.load()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        check(stream,rotary=True)
