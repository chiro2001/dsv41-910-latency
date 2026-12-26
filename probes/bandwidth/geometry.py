"""Byte accounting for eight logical ranks. EP groups divide the expert count."""
import numpy as np

H=5120
CHUNK=32768
SPECS=[('target',40,384,36),('draft',3,128,15)]
def shape(ep):
    if ep not in (1,2,4,8):
        raise ValueError('EP groups must divide eight')
    width=2304//(8//ep)
    return (H*width,(H//2)*((width+63)//64*64))
def load(path,length):
    with np.load(path,allow_pickle=False) as ids:
        out=[]
        for key,layers,e,slots in SPECS:
            x=ids[key+str(length)].astype(np.int32)
            assert x.shape==(256,layers,slots) and x.min()>=0 and x.max()<e
            out.append(x)
        return out

def owner_ids(x,e,ep,policy):
    """Stable compact expert IDs on one proxy owner per layer, -1 for unused slots."""
    if policy in ('slots','sorted','stable'):
        assert ep==1
        if policy=='sorted':
            return np.sort(x,axis=-1)
        if policy=='stable':
            # Mark all but the first occurrence without changing the read order.
            result=x.copy()
            for i in range(1,x.shape[-1]):
                result[...,i]=np.where((x[...,:i]==x[...,i,None]).any(-1),-1,x[...,i])
            return result
        return x
    if ep not in (1,2,4,8) or e%ep:
        raise ValueError('Unsupported owner count')
    width=e//ep
    a=np.sort(x,axis=-1)
    groups=a[...,None]//width==np.arange(ep)
    first=np.diff(a,axis=-1,prepend=-1)!=0
    if policy=='busy':
        n=np.sum(groups&first[...,None],axis=-2)
        take=(n*64+groups.sum(axis=-2)).argmax(axis=-1)
    elif policy=='fixed0':
        take=np.zeros(x.shape[:-1],dtype=np.int32)
    else:
        raise ValueError('Unsupported owner policy')
    return np.where(first & (a//width==take[...,None]),a%width,-1)

def tables(traces,ep,policy):
    return [owner_ids(x,s[2],ep,policy) for x,s in zip(traces,SPECS)]

def counts(arr):
    return (arr>=0).sum(axis=-1)

def pool_size(ep):
    return sum(e//ep*layers for _,layers,e,_ in SPECS)*sum(shape(ep))//CHUNK

def plans(arrays,ep,i):
    offset=0
    segments=[]
    for a,(_,layers,e,slots) in zip(arrays,SPECS):
        for j in range(layers):
            row=a[i,j]
            used=row[row>=0].astype(np.int32)
            for sz in shape(ep):
                assert sz%CHUNK==0
                b=sz//CHUNK
                part=offset+used[:,None]*b+np.arange(b,dtype=np.int32)[None,:]
                segments.append(part.ravel())
                offset+=b*(e//ep)
    assert len(segments)==86 and offset==pool_size(ep)
    return segments

CASES=((1,'slots'),(1,'busy'),(2,'busy'),(4,'busy'),(8,'busy'),(8,'fixed0'))

ORDER=((1,'slots'),(1,'sorted'),(1,'stable'),(1,'busy'))

def per_block(blocks):
    largest=36*max(shape(8))//CHUNK
    return ((largest+blocks-1)//blocks+1+7)//8*8

def pack(segments,blocks):
    width=per_block(blocks)
    assert 0<width<=24576
    out=np.zeros((len(segments),blocks,width),np.int32)
    for d,s in zip(out,segments):
        q,r=divmod(s.size,blocks)
        d[:,0]=q
        d[:r,0]+=1
        d[:,1:q+1]=s[:q*blocks].reshape(q,blocks).T
        if r:
            d[:r,q+1]=s[q*blocks:]
    return out

def checksum(segments,blocks,ref):
    """Independent int32 reductions of first and last 16 halfwords per tile."""
    out=np.zeros((len(segments),blocks,32),dtype=np.int32)
    for d,s in zip(out,segments):
        q,r=divmod(s.size,blocks)
        d[:]=ref[s[:q*blocks]].reshape(q,blocks,32).sum(axis=0,dtype=np.int32)
        if r:
            d[:r]+=ref[s[q*blocks:]]
    return out
