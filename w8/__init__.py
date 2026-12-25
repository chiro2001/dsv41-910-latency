"""Integer dot products for short 910 verification batches."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Tile:
    parts:int
    bk:int
    order:str='nk'
    scales:str='together'
    unroll:int=1

    def __post_init__(self):
        if self.parts%24 or self.parts<24 or self.parts>384:raise ValueError('24 Cube cores on 910_9382')
        if self.bk%32 or self.bk<64 or self.bk>1024:raise ValueError(self.bk)
        if self.order not in ('nk','kn','blocked'):raise ValueError(self.order)
        if self.scales not in ('together','weight','token'):raise ValueError(self.scales)
        if self.unroll not in (1,2,4):raise ValueError(self.unroll)

    @property
    def spec(self):
        return f'{self.parts}x{self.bk}x{self.unroll}-{self.order}-{self.scales}'

    @classmethod
    def parse(cls,spec):
        a,*b=spec.split('-')
        fields=list(map(int,a.split('x')))
        return cls(*fields[:2],*b,unroll=fields[2] if len(fields)==3 else 1)

    def widths(self,k,n):
        assert n%32==0 and k%(self.bk*self.unroll)==0,(k,n,self.spec)
        a,r=divmod(n//32,self.parts)
        assert a>0 and (a+int(r>0))*32*self.bk<=65536,(a,r,self.spec)
        return a*32,r

    def pack(self,w):
        if w.device.type=='npu':
            import torch_npu as tn
            if int(tn.get_npu_format(w)) not in (0,2):w=tn.npu_format_cast(w,2)
        k,n=w.shape
        a,r=self.widths(k,n)
        assert w.dtype==torch.int8
        if self.order=='nk':return w.T.contiguous()
        if self.order=='kn':return w.contiguous()
        def flatten(m,bn):
            return m.reshape(k//self.bk,self.bk,-1,bn).permute(2,0,3,1).contiguous().view(-1)
        if r==0:return flatten(w,a)
        off=r*(a+32)
        return torch.cat([flatten(w[:,:off],a+32),flatten(w[:,off:],a)])

    def launch(self,x,packed,ws,xs):
        from .matmul import call
        return call(self,x,packed,ws,xs)

    def cpu_test(self,k,n):
        # All output columns, including the ragged final column group.
        a,r=self.widths(k,n)
        w=torch.randint(-128,128,(k,n),dtype=torch.int8)
        p=self.pack(w)
        last=0
        for i in range(self.parts):
            bn=a+32*(i<r)
            off=i*a+min(i,r)*32
            assert off==last
            for h in range(0,k,self.bk):
                if self.order=='nk':
                    v=p[off:off+bn,h:h+self.bk].T
                elif self.order=='kn':
                    v=p[h:h+self.bk,off:off+bn]
                else:
                    first=off*k+h*bn
                    v=p[first:first+bn*self.bk].view(bn,self.bk).T
                assert torch.equal(v,w[h:h+self.bk,off:off+bn])
            last+=bn
        assert last==n
        return self.parts*(k//self.bk)
