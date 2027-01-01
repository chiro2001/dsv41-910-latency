"""纯 NumPy 顺序模型。仅检验分割、索引和合并路径，数值由真实诊断另验。"""
import numpy as np
from row_dispatch import N, D, S, K, TP, LOCAL, C, EXPERTS, codes, marker_rows, sender_layout, receiver_layout, validate_matrix


def quant(x):
    s = np.abs(x).max(axis=1) / np.float32(127)
    s[s==0] = 1
    return np.rint(x / s[:,None]).astype(np.int8), s


def sizes(sent_rows):
    native = sent_rows*(D+4)
    tag = sent_rows*(2*C)
    return dict(rows=sent_rows, native_bytes=native, marker_bytes=tag, saved_bytes=native-tag,
                combine_bytes=sent_rows*D*2)


def plan(seed=7, skew=False):
    g = np.random.default_rng(seed)
    # 小宽度的 BF16 可表示值。仅用于检验行顺序，保留真实 TP、TopK、专家和行数。
    x = g.integers(-240,240,(N,16)).astype(np.float32)
    ids = np.empty((TP,LOCAL,K),np.int32)
    for rank in range(TP):
        choices = range(TP*EXPERTS)
        if skew:
            choices = list(range(EXPERTS)) + list(range(rank*EXPERTS,(rank+1)*EXPERTS)) if rank else range(EXPERTS)
        for i in range(LOCAL):
            ids[rank,i] = g.choice(choices,K,replace=False)
    w = g.random(ids.shape,dtype=np.float32)
    # 允许同一专家内的任意次序。两路共享的是算子实际给出的索引，不依赖稳定排序。
    first = np.stack([np.lexsort((g.random(S),part.ravel())) for part in ids])
    splits = np.stack([np.bincount(part.ravel()//EXPERTS,minlength=TP) for part in ids])
    validate_matrix([(s,r,False) for s,r in zip(splits,splits.T)])
    second = []
    for rank,count in enumerate(splits.sum(axis=0)):
        recv = np.concatenate([np.sort(v.ravel()[v.ravel()//EXPERTS==rank]) for v in ids]) % EXPERTS
        second.append(np.lexsort((g.random(count),recv)))
    return x,ids,w,first,splits,second


def exchange(send,splits):
    pieces = [np.split(a,np.cumsum(row)[:-1]) for a,row in zip(send,splits)]
    return [np.concatenate(part) for part in zip(*pieces)]


def simulate(data, candidate, damage=None):
    x,ids,w,first,splits,second = data
    groups = []
    active = []
    for rank,order in enumerate(first):
        places = order//K
        source = np.asarray(codes(rank), np.float32)[places]
        sender_layout(ids[rank],order,places,splits[rank])
        groups.append(ids[rank].ravel()[order])
        if candidate:
            active.append(source)
        else:
            active.append(x[rank*LOCAL+places])
    labels = [part%EXPERTS for part in exchange(groups,splits)]
    if candidate:
        tagged = exchange(active,splits)
        if damage=='row':
            tagged[0][0,0] = (tagged[0][0,0]+1)%LOCAL
        if damage=='source':
            tagged[0][0,1] = (tagged[0][0,1]+1)%TP
        received = [quant(x[marker_rows(a,r)]) for a,r in zip(tagged,splits.T)]
    else:
        q,sc = zip(*(quant(v) for v in active))
        received = list(zip(exchange(q,splits),exchange(sc,splits)))
    outs, evidence = [], []
    for rank, (order, (q,s), tags) in enumerate(zip(second,received,labels)):
        counts = np.bincount(tags,minlength=EXPERTS)
        receiver_layout(tags,order,counts,splits[:,rank])
        evidence.extend((q,s,tags,counts,q[order],s[order],order))
        # 专家只用可区分行、路和专家的代理函数，返回前保留原生两轮逆置换和 A2AV。
        y = q[order].astype(np.float32)*s[order,None] + (rank*EXPERTS+tags[order,None]).astype(np.float32)
        outs.append(y[np.argsort(order)])
    restored = exchange(outs,splits.T)
    combined = []
    for rank,values in enumerate(restored):
        by_slot = values[np.argsort(first[rank])].reshape(LOCAL,K,-1)
        weighted = np.zeros_like(by_slot[:,0])
        for j in range(K):
            weighted += w[rank,:,j,None]*by_slot[:,j]
        combined.append(weighted)
    return evidence + [np.concatenate(combined)]


def mismatches(a,b):
    assert len(a)==len(b)
    return [i for i,(x,y) in enumerate(zip(a,b)) if x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes()]


if __name__=='__main__':
    print('每路名义发送量',sizes(S))
    for skew in (False,True):
        data = plan(skew=skew)
        splits = data[4]
        mismatched = mismatches(simulate(data,False),simulate(data,True))
        print('偏斜',skew,'各路收包行数',splits.sum(0).tolist(),'全组去本路',sizes(int(splits.sum()-splits.trace())),
              '差异',mismatched)
        assert not mismatched
