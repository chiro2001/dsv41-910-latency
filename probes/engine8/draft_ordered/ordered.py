"""BS1, K=5. BF16 [5,4,5120], FP32 [5,4], BF16 [5,5120], integer [5]."""
import triton
import triton.language as tl

@triton.jit
def ordered_project(x, p, y, index):
    pid = tl.program_id(0)
    row = pid // 5
    t = tl.load(index+row)
    tl.device_assert((t>=0)&(t<5), 'invalid sample row')
    t = tl.where((t>=0)&(t<5),t,0).to(tl.int32)
    ix = (pid % 5)*1024 + tl.arange(0, 1024)
    ptr = x+t*20480+ix
    q = p+t*4
    a = tl.load(ptr).to(tl.float32)*tl.load(q)
    b = tl.load(ptr+5120).to(tl.float32)*tl.load(q+1)
    c = tl.load(ptr+10240).to(tl.float32)*tl.load(q+2)
    d = tl.load(ptr+15360).to(tl.float32)*tl.load(q+3)
    # Reassociation can change BF16 tokens at a rounding boundary.
    tl.store(y+row*5120+ix, (((a+b)+c)+d).to(tl.bfloat16))
