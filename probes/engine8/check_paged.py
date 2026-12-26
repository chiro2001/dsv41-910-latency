"""Compare native and paged SWA / prefix paths, including graph replay."""
from pathlib import Path
import argparse
import sys
import torch
import torch_npu

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'runner'))
from paged_reference import case

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sparse',action='store_true',help='Test T6 Top-K instead of the SWA and prefix paths')
    ap.add_argument('--rotate',action='store_true',help='Include inverse RoPE on the attention output')
    ap.add_argument('--reuse',action='store_true',help='Reuse one sparse selection in four successive layers')
    args=ap.parse_args()
    if args.reuse and not args.sparse:ap.error('--reuse requires --sparse')
    from vllm_ascend.utils import enable_custom_op
    assert enable_custom_op()
    torch.npu.set_device(0)
    torch.ops.load_library(str(Path(__file__).resolve().parents[2]/'qkv/build/paged.so'))
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(),torch.npu.stream(stream):
        if args.sparse:
            for ratio in (1,2):
                for cap in (8192,1152,16384):
                    case(6,'npu:0',stream,ratio=ratio,cap=cap,sparse=True,rotate=args.rotate,reuse=args.reuse)
        else:
            for t,ratio in ((6,1),(6,2),(6,0),(5,0)):
                case(t,'npu:0',stream,ratio=ratio,rotate=args.rotate)
