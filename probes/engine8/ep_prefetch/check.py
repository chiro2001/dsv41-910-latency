"""Compare the T6 EP8 launch ABI with a reference, with no vLLM or checkpoint."""
import argparse
import ctypes as c
from pathlib import Path
from statistics import median


def cases():
    # One 8-row product consumes at most 16 signed nibbles per channel.
    yield []
    for n in range(1,37):
        yield [1]*n
    yield [3,1,4,2,1]
    yield [6]*6
    yield [1,6,1,1,5,3]
    yield [9,18,9]  # synthetic stress for the >8 row loop
    yield [36]


def bind(path):
    fn = c.CDLL(str(path.resolve(strict=True)), mode=c.RTLD_LOCAL).lx_ep8_gemm_launch
    fn.argtypes = [c.c_void_p]*6 + [c.c_uint32]*6
    fn.restype = None
    return fn


def check(torch, ops, k, n, width, schedule, repeats):
    def rand(*dims):
        return torch.randint(-128,128,dims,dtype=torch.int8,device='npu')

    def tags(sizes, offset):
        ids = sorted((offset+5*j)%48 for j in range(len(sizes)))
        live = [(i<<8)|r for i,r in zip(ids,sizes) for _ in range(r)]
        return torch.tensor(live+[-1]*(36-len(live)),dtype=torch.int32,device='npu')

    def call(i, t):
        ops[i](torch.npu.current_stream().npu_stream, x.data_ptr(), t.data_ptr(),
               w.data_ptr(), scale.data_ptr(), out[i].data_ptr(), 36,k,n,width,48,schedule)

    w = rand(48,n//64,k,32)
    x = rand(36,k)
    # VDEQF16 picks up the FP32 scale bits from each uint64.
    scale = torch.full((48,n),0x3b800000,dtype=torch.int64,device='npu')
    out = [torch.empty((72,n),dtype=torch.float16,device='npu') for _ in ops]
    checked = 0
    for j,sizes in enumerate(cases()):
        t = tags(sizes,j)
        for y in out:
            y.fill_(-1234.)
        torch.npu.synchronize()
        for i in range(len(ops)):
            call(i,t)
        torch.npu.synchronize()
        ref = out[0].cpu()
        if not torch.isfinite(ref).all() or not (ref[2*sum(sizes):]==-1234.).all():
            raise ValueError(('Invalid reference',k,sizes))
        for i in range(1,len(out)):
            diff = (ref.view(torch.int16)!=out[i].cpu().view(torch.int16)).sum().item()
            if diff:
                raise ValueError(('FP16 bit mismatch',k,i,sizes,diff))
        checked += 1
    print('K',k,'checked',checked,'per library',flush=True)
    if not repeats:
        return

    stream = torch.npu.Stream()
    for m in (3,5,7,8,9,11):
        plans = [tags([1]*m,7*j) for j in range(24)]
        graphs = []
        samples = [[] for _ in ops]
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            for i in range(len(ops)):
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    for t in plans:
                        call(i,t)
                graph.replay()
                graphs.append(graph)
            torch.npu.synchronize()
            for j in range(repeats):
                for p in range(len(ops)):
                    i = (p+j)%len(ops)
                    start,stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(3):
                        graphs[i].replay()
                    stop.record()
                    stop.synchronize()
                    samples[i].append(start.elapsed_time(stop)*1000/(3*len(plans)))
        print('K',k,'experts',m,'median_us',[round(median(s),3) for s in samples],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('libs',type=Path,nargs='+',help='reference first, then candidate(s)')
    parser.add_argument('--cores',type=int,choices=(20,24),default=24)
    parser.add_argument('--repeats',type=int,default=12,help='0 checks only')
    args=parser.parse_args()
    if len(args.libs)<2 or args.repeats<0:
        parser.error('Need reference and candidate, and nonnegative repeats')
    import torch
    import torch_npu  # noqa: F401
    if torch.npu.device_count()!=1:
        raise ValueError('Expose one idle device')
    torch.npu.set_device(0)
    torch.manual_seed(777)
    functions=[bind(p) for p in args.libs]
    for shape in ((5120,4608,128,0 if args.cores==20 else 6),(2304,5120,512,4)):
        check(torch,functions,*shape,args.repeats)
