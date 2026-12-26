"""Compare native and paged SWA / prefix paths, including graph replay."""
from pathlib import Path
import sys
import torch
import torch_npu

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'runner'))
from paged_reference import case

if __name__=='__main__':
    from vllm_ascend.utils import enable_custom_op
    assert enable_custom_op()
    torch.npu.set_device(0)
    torch.ops.load_library(str(Path(__file__).resolve().parents[2]/'qkv/build/paged.so'))
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(),torch.npu.stream(stream):
        for t,ratio in ((6,1),(6,2),(6,0),(5,0)):
            case(t,'npu:0',stream,ratio=ratio)
