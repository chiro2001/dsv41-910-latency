"""Recompute partial-rank vLLM timings and check graph and expert coverage."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'deploy/ascend'))
from report import AUX_TP, AUX_EP, W8_EP, W8_TP, W8_PROFILES, check_hooks, DRAFTS, ACCEPTED, PROPOSED
import operators


def read(path, physical, profile, extras=None):
    with path.open() as f:
        rows=list(map(json.loads,f))
    config=rows.pop(0)
    assert config['kind']=='config' and config['logical']==8 and config['physical']==physical
    assert config['profile']==profile and config['synthetic']==4.661
    shared = path.stem in ('eps8a2','tps8a2')
    assert config.get('share')==('1,1' if shared else None)
    assert config.get('shared_stream',False) is (path.stem=='epshared2')
    assert config['load']=='dummy' and config['engram_cpu'] and config['engram_vocab_size']==8192
    if extras is not None:
        assert config.get('extras','')==extras and not config.get('validate_aux',False)
    dynamic='dynamic910' in config.get('extras','')
    assert len(config['shards'])==physical
    for rank,shard in enumerate(config['shards']):
        assert shard['rank']==rank
        for tag,count,e in [('target',40,48),('draft',3,16)]:
            ep=profile.endswith('-ep')
            if not ep:
                e*=8
            assert shard[tag]==dict(layers=count,local=e,w1=[e,5120,576 if ep else 72],
                                    w2=[e,2304 if ep else 320,640],
                                    buffers=count*2,owner=rank)
        events=shard['events']
        for t,expected in [(6,81),(5,7)]:
            key='tp' if physical==1 else 'hccl'
            assert events[str((key,'sum',(t,5120),-1))]==(expected*3 if t==6 and dynamic else expected),events
        assert events[str(('tp','gather',(5,16160),-1))]==1
        assert events[str(('tp','gather',(6,640),-1))]==1
    warm=rows.pop(0)
    assert warm['kind']=='warm'
    digests=[warm['output']]
    stats={}
    for length in (128,2048):
        times=[[] for _ in range(physical)]
        drafts=accepted=0
        for seed in (77,78,79):
            item=rows.pop(0)
            assert item['kind']=='timing' and item['tokens']==512 and item['seed']==seed and item['prompt']==length
            assert len(item['ms'])==physical
            if dynamic:
                limits=set(item['upper'])
                assert (limits=={0} if length==2048 else limits=={0,512,1025}),limits
            if seed==77:
                assert len(item['hooks'])==physical
                for rank, hooks in enumerate(item['hooks']):
                    check_hooks(dict(rank=rank,hooks=hooks),profile,probe_shared=shared)
            for values,series in zip(times,item['ms']):
                assert len(series)==len(item['ms'][0]) and len(series)>64
                assert all(math.isfinite(t) and 0<t<200 for t in series)
                values.extend(series)
            c=item['counters']
            assert 0<=c[ACCEPTED]<=c[PROPOSED]==c[DRAFTS]*5
            accepted+=c[ACCEPTED]
            drafts+=c[DRAFTS]
            digests.append(item['output'])
        diagnostic=rows.pop(0)
        assert diagnostic['kind']=='diagnostic' and diagnostic['prompt']==length and len(diagnostic['parts'])==physical
        for intervals in diagnostic['parts']:
            assert len(intervals)>6
            assert all(len(p)==5 and all(math.isfinite(v) and v>=0 for v in p) for p in intervals)
        t=times[0]
        parts=list(map(mean,zip(*diagnostic['parts'][0])))
        step=mean(t)
        p95=sorted(t)[math.ceil(.95*len(t))-1]
        stats[length]=step
        print(profile,physical,length,'n',len(t),'ms',round(step,6),'p95',round(p95,6),
              'norm',round(4661/step,2),'synthetic',round(1+accepted/drafts,4),
              'rank means', [round(mean(series),4) for series in times],
              'events', [round(v,4) for v in parts])
    assert not rows
    assert all(len(v)==64 and int(v,16) for v in digests)
    return digests,stats


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    a=ap.parse_args()
    meta='meta910,engram910,scan910'
    dyn=meta+',dynamic910'
    groups=[
        (1,'native1','native-ep',[('epaux1',AUX_EP,dyn)]),
        (1,'tpnative1','native',[('tpnz1','fast-qb-wo-nz-draft',''),('tpdyn1','fast-qb-wo-nz-draft',dyn)]),
        (2,'native2','native-ep',[('qb2','fast-qb-ep',''),('qb2trace','fast-qb-ep',''),
                                  ('stream2','fast-qb-stream-ep',''),('wostream2','fast-qb-wo-stream-ep',''),
                                  ('epmeta2','fast-qb-wo-stream-ep',meta),('epdyn2','fast-qb-wo-stream-ep',dyn),
                                  ('epaux2',AUX_EP,dyn),('epshared2',AUX_EP,dyn),
                                  ('native2trace','native-ep',''),('eps8a2',AUX_EP,dyn),
                                  ('epw8v2',W8_EP,dyn)]),
        (2,'tpnative2','native',[('tpnz2','fast-qb-wo-nz-draft',''),
                                 ('tpmeta2','fast-qb-wo-nz-draft',meta),('tpdyn2','fast-qb-wo-nz-draft',dyn),
                                 ('tpauxnamed2',AUX_TP,dyn),('tpnative2trace','native',''),('tps8a2',AUX_TP,dyn),
                                 ('tpw8v2',W8_TP,dyn)])]
    for n,ref,layout,candidates in groups:
        base,base_ms=read(a.root/(ref+'.jsonl'),n,layout,'')
        for name,profile,extra in candidates:
            out,ms=read(a.root/(name+'.jsonl'),n,profile,extra)
            assert out==base,(ref,name,'different dummy token sequence')
            print(ref,'to',name,'matched',len(out),'mean delta ms',
                  [round(ms[k]-base_ms[k],4) for k in ms])
    for name in ('native2trace','tpnative2trace','qb2trace','stream2','wostream2','tpnz1','tpnz2',
                 'tpmeta2','epmeta2','epdyn2','tpdyn1','tpdyn2','epaux1','epaux2','tpauxnamed2','eps8a2','tps8a2',
                 'epw8v2','tpw8v2'):
        path=a.root/(name+'kernels.csv')
        profile=operators.summarize(path)
        assert profile['cycles']==14 and profile['fixed_order']
        assert profile['stage_map']==('T6K5-native-v1' if 'native' in name else 'T6K5-QB-v1')
        assert len(profile['stage_cycle_ms'])==(17 if name.endswith('1') else 19)
        assert abs(sum(profile['positions_us'].values())/1000-profile['sum_position_medians_ms'])<1e-5
        assert abs(sum(profile['stage_cycle_ms'].values())-profile['device_cycle_ms'])<1e-5
        assert profile['records_per_cycle']=={'native2trace':2466,'tpnative2trace':2337,'epaux1':1327,
                                              'qb2trace':1766,'tpnz1':1411,'tpmeta2':1507,'epmeta2':1507,
                                              'epdyn2':1424,'tpdyn2':1424,'tpdyn1':1327,'epaux2':1424,'tpauxnamed2':1424,
                                              'eps8a2':1424,'tps8a2':1424,'epw8v2':1424,'tpw8v2':1424}.get(name,1508)
        if 'meta' in name or 'dyn' in name or 'aux' in name or 's8a' in name or 'w8v' in name:
            calls={row['op']:row['calls_per_step'] for row in profile['by_name']}
            assert calls['plan_lookup']==(10 if 'meta' in name else 6) and calls['bs1_ngram']==1
            assert calls.get('visible',0)==(0 if 'meta' in name else 2)
            if 's8a' in name or 'w8v' in name:
                assert all(sum(v for k,v in calls.items() if 'lx_share_'+op in k)==43 for op in ('up','down'))
                assert calls['QuantMatmulWeightNz']==44
            assert calls['lxr_categorical_sample_1k']==5 and calls['lxr_categorical_finalize_1k']==1
        print(name,'rank 0 device ms',round(profile['device_cycle_ms'],4),
              'position medians ms',round(profile['sum_position_medians_ms'],4))


if __name__=='__main__':
    main()
