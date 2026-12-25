"""Project recorded dummy routing on eight owners. Scheduling is CPU-side, untimed."""
from collections import Counter
import json
import numpy as np

def assign(row,e,policy):
    # Expert major: all tokens using the same expert stay together.
    hits=Counter(row)
    owners=[[] for _ in range(8)]
    def add(r,x,slot):
        owners[r].append((slot,hits[x]))
    if policy in ("pair","pairfixed"):
        # Both ranks are required. Each has half the expert hidden channels.
        for x in hits:
            r,i=divmod(x,e)
            peer=(r+1+i%7)%8 if policy=="pair" else r^1
            add(r,x,i)
            add(peer,x,e+i)
    elif policy=="stripe":
        for x in hits:add(x%8,x,x//8)
    elif policy=="ideal":
        # A lower-load control: unlimited choice of rank, compact local labels.
        for x in sorted(hits,key=lambda x:-hits[x]):
            r=min(range(8),key=lambda t:(len(owners[t]),sum(c for _,c in owners[t])))
            add(r,x,len(owners[r]))
    else:
        replicas=int(policy[1:])*e//100
        todo=[]
        for x in hits:
            r,i=divmod(x,e)
            # Every 4th, every 2nd or every expert, for equal memory on all ranks.
            if replicas and i%(e//replicas)==0:
                j=i//(e//replicas)
                peer=(r+1+j%7)%8
                todo.append((x,r,i,peer,e+j))
            else: add(r,x,i)
        # Greedy two choices. First place all experts without a replica.
        for x,r,i,peer,j in todo:
            def score(t):return len(owners[t]),sum(c for _,c in owners[t])
            if score(r)<=score(peer):add(r,x,i)
            else:add(peer,x,j)
    factor=2 if policy in ("pair","pairfixed") else 1
    assert sum(map(len,owners))==factor*len(hits)
    assert sum(c for v in owners for _,c in v)==factor*len(row)
    worst=max(owners,key=lambda v:(len(v),sum(c for _,c in v)))
    assert len(set(i for i,c in worst))==len(worst)
    return sorted(i for i,c in worst for _ in range(c)),len(worst)

def main():
    trace=np.load("routes.npz")
    plan={}
    for name,raw in trace.items():
        e=48 if name.startswith("target") else 16
        rows=raw.reshape(-1,raw.shape[-1]).tolist()
        for policy in ("r0","stripe","r25","r50","r100","ideal","pair","pairfixed"):
            seq=[assign(row,e,policy) for row in rows]
            padded=np.full((len(rows),raw.shape[-1]),255,dtype=np.uint8)
            n=[]
            for i,(row,_) in enumerate(seq):
                padded[i,:len(row)]=row
                n.append(len(row))
            count=np.array([h for _,h in seq])
            plan[name+"_"+policy]=padded.reshape(raw.shape)
            print(json.dumps(dict(tag=name,policy=policy,hits=count.mean(),p95=int(np.quantile(count,.95)),
                     rows=float(np.mean(n)),max_rows=max(n),hist=np.bincount(count).tolist())),flush=True)
    np.savez_compressed("plan.npz",**plan)
if __name__=="__main__":main()
