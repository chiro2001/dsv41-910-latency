"""Recompute partial-rank vLLM timings and check graph and expert coverage."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'deploy/ascend'))
from report import (AUX_TP, AUX_EP, W8_EP, W8_TP, WKV_EP, WKV_TP, WKV_PROFILES, FUSED_WKV_EP, FUSED_WKV_TP,
                    check_hooks, DRAFTS, ACCEPTED, PROPOSED)
import operators


def read(path, physical, profile, extras=None, *, reject=False):
    with path.open() as f:
        rows=list(map(json.loads,f))
    config=rows.pop(0)
    assert config['kind']=='config' and config['logical']==8 and config['physical']==physical
    assert config['profile']==profile and config['synthetic']==(None if reject else 4.661)
    shared = path.stem in ('eps8a2','tps8a2')
    wkv = profile in WKV_PROFILES
    boundary = 'both' if path.stem in ('epb2','tpb2') else None
    assert config.get('boundary')==boundary
    assert config.get('wkv') is None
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
        assert events.get(str(('tp','gather',(6,3712),0)),0)==(6 if wkv else 0)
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
                    check_hooks(dict(rank=rank,hooks=hooks),profile,probe_shared=shared,probe_wkv=wkv,
                                probe_boundary=boundary)
                    if wkv:
                        assert hooks['engram_tp8']['widths']==[3712]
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
              'norm',round(4661/step,2),'dummy rejection' if reject else 'synthetic',round(1+accepted/drafts,4),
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
        (1,'native1','native-ep',[('epaux1',AUX_EP,dyn),('epfull1',FUSED_WKV_EP,dyn)]),
        (1,'tpnative1','native',[('tpnz1','fast-qb-wo-nz-draft',''),('tpdyn1','fast-qb-wo-nz-draft',dyn),
                                 ('tpfull1',FUSED_WKV_TP,dyn)]),
        (2,'native2','native-ep',[('qb2','fast-qb-ep',''),('qb2trace','fast-qb-ep',''),
                                  ('stream2','fast-qb-stream-ep',''),('wostream2','fast-qb-wo-stream-ep',''),
                                  ('epmeta2','fast-qb-wo-stream-ep',meta),('epdyn2','fast-qb-wo-stream-ep',dyn),
                                  ('epaux2',AUX_EP,dyn),('epshared2',AUX_EP,dyn),
                                  ('native2trace','native-ep',''),('eps8a2',AUX_EP,dyn),
                                  ('epw8v2',W8_EP,dyn),('epwkv2',WKV_EP,dyn),('epb2',WKV_EP,dyn)]),
        (2,'tpnative2','native',[('tpqb2','fast-qb',''),('tpnz2','fast-qb-wo-nz-draft',''),
                                 ('tpmeta2','fast-qb-wo-nz-draft',meta),('tpdyn2','fast-qb-wo-nz-draft',dyn),
                                 ('tpauxnamed2',AUX_TP,dyn),('tpnative2trace','native',''),('tps8a2',AUX_TP,dyn),
                                 ('tpw8v2',W8_TP,dyn),('tpwkv2',WKV_TP,dyn),('tpb2',WKV_TP,dyn)])]
    for n,ref,layout,candidates in groups:
        base,base_ms=read(a.root/(ref+'.jsonl'),n,layout,'')
        for name,profile,extra in candidates:
            out,ms=read(a.root/(name+'.jsonl'),n,profile,extra)
            assert out==base,(ref,name,'different dummy token sequence')
            print(ref,'to',name,'matched',len(out),'mean delta ms',
                  [round(ms[k]-base_ms[k],4) for k in ms])
    for native,baseline,fast,fused in [('eprej1','native-ep','epbrej1',FUSED_WKV_EP),
                                       ('tprej1','native','tpbrej1',FUSED_WKV_TP)]:
        def counters(name):
            with (a.root/(name+'.jsonl')).open() as f:
                return [x['counters'] for x in map(json.loads,f) if x['kind']=='timing']
        ref,_=read(a.root/(native+'.jsonl'),1,baseline,'',reject=True)
        digests,_=read(a.root/(fast+'.jsonl'),1,fused,dyn,reject=True)
        assert digests==ref and counters(native)==counters(fast)
        info=operators.summarize(a.root/(fast+'kernels.csv'))
        assert info['cycles']>=6 and info['fixed_order'] and info['stage_map']=='T6K5-boundary-v1'
        assert info['records_per_cycle']==1210 and len(info['stage_cycle_ms'])==17
        assert abs(sum(info['stage_cycle_ms'].values())-info['device_cycle_ms'])<1e-5
        calls={row['op']:row['calls_per_step'] for row in info['by_name']}
        assert calls['lx_roll']==39 and calls['lxr_ffn_gate']==43 and 'Mm' not in calls
        assert 'hcom_allReduce' not in calls
    for name in ('native2trace','tpnative2trace','qb2trace','tpqb2','stream2','wostream2','tpnz1','tpnz2',
                 'tpmeta2','epmeta2','epdyn2','tpdyn1','tpdyn2','epaux1','epaux2','tpauxnamed2','eps8a2','tps8a2',
                 'epw8v2','tpw8v2','epwkv2','tpwkv2','epb2','tpb2','epfull1','tpfull1'):
        path=a.root/(name+'kernels.csv')
        profile=operators.summarize(path)
        assert profile['cycles']==14 and profile['fixed_order']
        fused=name in ('epb2','tpb2','epfull1','tpfull1')
        assert profile['stage_map']==('T6K5-boundary-v1' if fused else
                                      'T6K5-native-v1' if 'native' in name else 'T6K5-QB-v1')
        assert len(profile['stage_cycle_ms'])==(17 if name.endswith('1') else 19)
        assert abs(sum(profile['positions_us'].values())/1000-profile['sum_position_medians_ms'])<1e-5
        assert abs(sum(profile['stage_cycle_ms'].values())-profile['device_cycle_ms'])<1e-5
        assert profile['records_per_cycle']=={'native2trace':2466,'tpnative2trace':2337,'epaux1':1327,
                                              'qb2trace':1766,'tpqb2':1637,'epfull1':1210,'tpfull1':1210,'tpnz1':1411,
                                              'tpmeta2':1507,'epmeta2':1507,
                                              'epdyn2':1424,'tpdyn2':1424,'tpdyn1':1327,'epaux2':1424,'tpauxnamed2':1424,
                                              'eps8a2':1424,'tps8a2':1424,'epw8v2':1424,'tpw8v2':1424,
                                              'epwkv2':1430,'tpwkv2':1430,'epb2':1309,'tpb2':1309}.get(name,1508)
        if fused or any(part in name for part in ('meta','dyn','aux','s8a','w8v','wkv')):
            calls={row['op']:row['calls_per_step'] for row in profile['by_name']}
            assert calls['plan_lookup']==(10 if 'meta' in name else 6) and calls['bs1_ngram']==1
            assert calls.get('visible',0)==(0 if 'meta' in name else 2)
            if fused or 's8a' in name or 'w8v' in name or 'wkv' in name:
                assert all(sum(v for k,v in calls.items() if 'lx_share_'+op in k)==43 for op in ('up','down'))
                assert calls['QuantMatmulWeightNz']==(5 if fused else 44)
                if fused:
                    assert calls['lx_roll']==39 and calls['lxr_ffn_gate']==43 and 'Mm' not in calls
            assert calls['lxr_categorical_sample_1k']==5 and calls['lxr_categorical_finalize_1k']==1
        print(name,'rank 0 device ms',round(profile['device_cycle_ms'],4),
              'position medians ms',round(profile['sum_position_medians_ms'],4))


if __name__=='__main__':
    main()
