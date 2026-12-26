"""Portable, ordered per-layer MoE load for a fixed public BS=1 benchmark."""
from collections import Counter
from statistics import mean
from weights import require

# Layers, tokens, Top-K, experts owned per contiguous EP8 rank.
SPECS={'target':(40,6,6,48),'draft':(3,5,3,16)}


def aliases(table,tag):
    """Replace local expert numbers in order of first use, independently for
    every layer and owner. Preserve ownership, reuse, duplicates and slot order.
    """
    layers,t,k,cap=SPECS[tag]
    require(1<=len(table)<=512,'Unsupported route sample count')
    maps=[[{} for _ in range(8)] for _ in range(layers)]
    encoded=[]
    for step in table:
        require(len(step)==layers,'Incomplete layer set')
        group=[]
        for i,row in enumerate(step):
            require(len(row)==t*k and all(type(j) is int and 0<=j<8*cap for j in row),
                    'Invalid route ID or slot count')
            require(all(len(set(row[pos:pos+k]))==k for pos in range(0,t*k,k)),
                    'Repeated expert within the same token')
            out=[]
            for j in row:
                owner=j//cap
                names=maps[i][owner]
                out.append(owner*cap + names.setdefault(j,len(names)))
            group.append(out)
        encoded.append(group)
    return encoded


def validate(sample):
    require(type(sample['steps']) is int and 10<=sample['steps']<=512,'Invalid route sample size')
    for tag in SPECS:
        labels=sample[tag]
        require(len(labels)==sample['steps'] and aliases(labels,tag)==labels,
                'Routes are not canonical owner-local labels')
    return {k:sample[k] for k in ('steps','target','draft')}


def summary(sample):
    out={}
    for tag,(_,_,_,cap) in SPECS.items():
        counts=[]
        slots=[]
        for step in sample[tag]:
            for row in step:
                ids=Counter(j//cap for j in set(row))
                loads=Counter(j//cap for j in row)
                counts.append([ids[r] for r in range(8)])
                slots.append(max(loads.values()))
        out[tag]=dict(mean_unique_per_owner=mean(map(sum,counts))/8,
                      mean_unique_by_owner=list(map(mean,zip(*counts))),
                      mean_busiest_unique=mean(map(max,counts)),mean_busiest_slots=mean(slots))
    return out


def from_workers(rows,world):
    rows=sorted(rows,key=lambda x:x['rank'])
    require([x['rank'] for x in rows]==list(range(world)),'Missing route rank')
    require(all(len({x[k] for x in rows})==1 for k in ('steps','first_step')),
            'Unaligned route capture')
    result=dict(steps=rows[0]['steps'],**rows[0]['ids'])
    validate(result)
    result['agreement']={tag:len({x[tag+'_sha256'] for x in rows})==1 for tag in SPECS}
    result['load']=summary(result)
    return result


def collect(llm,generate,prompt,sampling,tok,args,dest,world=8):
    """Use separate requests after all measured, diagnostic and profiler calls."""
    import json
    results={}
    for n in map(int,args.lengths.split(',')):
        require(sorted(llm.collective_rpc('lx_route_begin'))==list(range(world)),
                'Not all ranks enabled routing capture')
        try:
            generate(llm,sampling,prompt(tok,n),min(args.tokens,512),args.temperature,args.seed)
        finally:
            rows=llm.collective_rpc('lx_route_finish')
        x=from_workers(rows,world)
        print('ROUTE_SAMPLE',n,x['steps'],x['agreement'],x['load'],flush=True)
        results[str(n)]=x
    with (dest/'routes.json').open('x') as f:
        json.dump(dict(profile=args.profile,world=world,samples=results),f,allow_nan=False,separators=(',',':'))


def inspect_samples(path,profile,lengths,world=8):
    import json
    data=json.loads(path.read_text())
    require(data['profile']==profile and data['world']==world and
            set(data['samples'])==set(map(str,lengths)), 'Inconsistent route sample metadata')
    labels={}
    stats={}
    for length,row in data['samples'].items():
        labels[length]=table=validate(row)
        agreement=row['agreement']
        require(set(agreement)==set(SPECS) and all(type(b) is bool for b in agreement.values()),
                'Missing route agreement checks')
        sizes=summary(table)
        require(row['load']==sizes,'Route load summary mismatch')
        stats[length]=dict(steps=table['steps'],agreement=agreement,**sizes)
    return labels,stats
