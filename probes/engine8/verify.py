"""Recompute partial-rank vLLM timings and check graph and expert coverage."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'deploy/ascend'))
from report import (AUX_TP, AUX_EP, W8_EP, W8_TP, WKV_EP, WKV_TP, WKV_PROFILES, FUSED_WKV_EP, FUSED_WKV_TP,
                    PAGED_EP, PAGED_TP, DUAL_TP, PAGED_PROFILES, DUAL_PROFILES, SPARSE_PROFILES,
                    SPARSE_DQ, SPARSE_EP, INVERSE_EP, INVERSE_DQ, INVERSE_PROFILES, ADD_EP, ADD_DQ, ADD_PROFILES,
                    check_hooks, DRAFTS, ACCEPTED, PROPOSED)
import operators

DUAL_PROBES={'tpdual1','tpdual2','tppd2','tpfx2'}
WINDOW_PROBES={'eppr1','tppage1','tppd2'}
PREFIX_PROBES={'epfxr1','tpfx2'}


def read(path, physical, profile, extras=None, *, reject=False):
    with path.open() as f:
        rows=list(map(json.loads,f))
    config=rows.pop(0)
    assert config['kind']=='config' and config['logical']==8 and config['physical']==physical
    assert config['profile']==profile and config['synthetic']==(None if reject else 4.661)
    sio = config.get('sio',False)
    if sio:
        assert physical==2 and profile=='fast-qb-wo-overlap-ep' and reject
        assert config['hccl_env']['HCCL_OP_EXPANSION_MODE']=='AIV'
        last = rows.pop()
        assert last['kind']=='sio'
        a,b = last['workers']
        assert a['rank']==0 and b['rank']==1 and a['captures']==b['captures']==236
        phases = a['phases']
        assert phases == b['phases'] and len(phases)==82 and min(phases)>0
        assert len(set(phases[:77])) == len(set(phases[77:])) == 1
    shared = path.stem in ('eps8a2','tps8a2')
    wkv = profile in WKV_PROFILES
    boundary = 'both' if path.stem in ('epb2','tpb2') else None
    assert config.get('boundary')==boundary
    dual=4 if path.stem in DUAL_PROBES else None
    paged='legacy-prefix' if path.stem in PREFIX_PROBES else path.stem in WINDOW_PROBES
    assert config.get('dual')==dual
    assert bool(config.get('paged'))==bool(paged)
    assert bool(config.get('prefix'))==(path.stem in PREFIX_PROBES)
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
            if sio:
                expected = 4 if t==6 else 2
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
                                probe_boundary=boundary,probe_dual=dual,probe_paged=paged)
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


def check_paged_reference(tests):
    assert [(x['t'],x['ratio']) for x in tests]==[(6,1),(6,2),(6,0),(5,0)]
    for x in tests:
        t,r=x['t'],x['ratio']
        ends=x['eager_ends']
        assert x['window_stride']==(73856 if r else 65536)
        assert x['cap']==8192 and len(ends)==192 and min(ends)==t
        assert max(ends)==(512*r+r-1 if r else 8192)
        assert {127,128,129,132,133,134,255,256,257}.issubset(ends)
        assert x['captures']==32 and x['replays']==68
        assert x['checked']==(len(ends)+2*x['replays'])*t*8*512
        assert len(x['us'])==2 and all(len(v)==64 for v in x['us'])
        assert all(math.isfinite(y) and y>0 for v in x['us'] for y in v)
        assert x['medians']==list(map(median,x['us']))
        print('attention T',t,'ratio',r,'native / paged us',*[round(v,4) for v in x['medians']])
    assert sum(x['checked'] for x in tests)==30900224


def check_sparse_reference(tests):
    assert [(x['ratio'],x['cap']) for x in tests]==[(r,c) for r in (1,2) for c in (8192,1152,16384)]
    for x in tests:
        r,cap=x['ratio'],x['cap']
        assert x['t']==6 and x['sparse'] is True and x['window_stride']==73856
        assert x['seed']==16042+r*10
        ends=x['eager_ends']
        assert len(ends)==192 and min(ends)==6 and max(ends)==cap
        assert {127,128,129,511,512,513,1023,1024,1025,1029,cap-1}.issubset(ends)
        assert (x['captures'],x['replays'])==(32,136)
        assert x['checked']==(len(ends)+2*x['replays'])*6*8*512
        assert len(x['timed_ends'])==64 and all(512*r+5<=n<=cap for n in x['timed_ends'])
        assert len(x['us'])==2 and all(len(v)==64 for v in x['us'])
        assert all(math.isfinite(y) and y>0 for v in x['us'] for y in v)
        assert x['medians']==list(map(median,x['us']))
        print('sparse ratio',r,'capacity',cap,'native / gather + attention us',
              *[round(v,4) for v in x['medians']])
    assert sum(x['checked'] for x in tests)==68419584


def check_paged_trace(root, name, profile, physical, *, long=False):
    path=root/(name+('L' if long else '')+'kernels.csv')
    info=operators.summarize(path)
    assert info['cycles']>=6 and info['fixed_order'],name
    assert info['stage_map']=='T6K5-boundary-v1',name
    assert len(info['stage_cycle_ms'])==(17 if physical==1 else 19)
    assert abs(sum(info['stage_cycle_ms'].values())-info['device_cycle_ms'])<1e-5
    assert abs(sum(info['positions_us'].values())/1000-info['sum_position_medians_ms'])<1e-5
    calls={row['op']:row['calls_per_step'] for row in info['by_name']}
    def count(needle):
        return sum(v for k,v in calls.items() if needle in k)
    dual=name in DUAL_PROBES or profile in DUAL_PROFILES
    prefix=(name in PREFIX_PROBES or profile in PAGED_PROFILES) and not long
    paged=prefix or name in WINDOW_PROBES or profile in PAGED_PROFILES
    assert calls['lx_roll']==39 and calls['lxr_ffn_gate']==(3 if dual else 43)
    assert count('lx_dual_gate')==(40 if dual else 0)
    assert count('lx_paged_swa')==(5 if paged else 0)
    assert count('lx_paged_prefixILi1')==(20 if prefix else 0)
    assert count('lx_paged_prefixILi2')==(18 if prefix else 0)
    sparse=profile in SPARSE_PROFILES and long
    assert count('lx_sparse_gather')==(38 if sparse else 0)
    assert count('lx_paged_sparseILi1')==(20 if sparse else 0)
    assert count('lx_paged_sparseILi2')==(18 if sparse else 0)
    assert calls.get('SparseFlashMlaVllm',0)==(0 if prefix or sparse else 38 if paged else 43)
    assert calls.get('hcom_allReduce',0)==(88 if physical==2 else 0)
    inverse=profile in INVERSE_PROFILES
    add=profile in ADD_PROFILES
    if add:
        assert count('lx_share_downILi96ELb1E')==43
        assert all(k['op']!='Add' for k in info['by_stage'] if k['stage']=='expert_and_shared')
    if profile in SPARSE_PROFILES:
        assert calls.get('InplacePartialRotaryMul')==(16 if long else 8)+43*(not inverse)
    if long and profile in SPARSE_PROFILES:
        assert info['records_per_cycle']==(1430 if physical==2 else 1331)-80*dual-43*inverse-43*add
    if not long:
        assert info['records_per_cycle']==(1210 if physical==1 else 1309)-80*dual-43*inverse-43*add
    print(path.name,'cycles',info['cycles'],'records',info['records_per_cycle'],
          'device ms',round(info['device_cycle_ms'],4),'position ms',round(info['sum_position_medians_ms'],4))


def check_rejection_pair(root, prefix, optimized, dyn):
    """Same physical ranks, layout, inputs and stock sampler across all paired runs."""
    ep=prefix=='ep'
    suffix='-ep' if ep else ''
    expected=None
    sparse=SPARSE_EP if ep else SPARSE_DQ
    inverse=INVERSE_EP if ep else INVERSE_DQ
    add=ADD_EP if ep else ADD_DQ
    for name,profile in ((prefix+'rej2','native'+suffix),(prefix+'qbrej2','fast-qb'+suffix),
                         ('eppgrej2' if ep else 'tpdqrej2',optimized),(prefix+'sprej2',sparse),
                         (prefix+'rotrej2',inverse),(prefix+'addrej2',add),
                         (prefix+'addrepeat2',add)):
        path=root/(name+'.jsonl')
        out,_=read(path,2,profile,dyn if profile in (optimized,sparse,inverse,add) else '',reject=True)
        with path.open() as f:
            counters=[x['counters'] for x in map(json.loads,f) if x['kind']=='timing']
        if expected is None:
            expected=out,counters
        assert len(out)==7 and len(counters)==6 and (out,counters)==expected,(prefix,name)
        if name==prefix+'addrepeat2':
            # Clean build repeat, no separate Level0 capture.
            continue
        for long in (False,True):
            if profile in (optimized,sparse,inverse,add):
                check_paged_trace(root,name,profile,2,long=long)
                continue
            trace=root/(name+('L' if long else '')+'kernels.csv')
            info=operators.summarize(trace)
            native=profile.startswith('native')
            assert info['stage_map']==('T6K5-native-v1' if native else 'T6K5-QB-v1')
            assert info['cycles']>=6 and info['fixed_order'] and len(info['stage_cycle_ms'])==19
            assert abs(sum(info['stage_cycle_ms'].values())-info['device_cycle_ms'])<1e-5
            assert info['records_per_cycle']==(2466 if ep else 2337) - (0 if native else 700)
            calls={r['op']:r['calls_per_step'] for r in info['by_name']}
            assert calls['SparseFlashMlaVllm']==43 and calls['hcom_allReduce']==88


def check_projection_scope(root):
    """Recompute the TP8 projection comparison from duration records, excluding gaps."""
    from stages910 import analyze
    rows=analyze(root/'tpaddrej2kernels.csv',False)['cycles']
    positions=[]
    assert len(rows)>=6
    for column in zip(*(x['positions'] for x in rows)):
        scope,stage,op=column[0][:3]
        assert all(x[:3]==column[0][:3] for x in column)
        if stage=='expert_and_shared':
            positions.append((scope,op,median(x[-1] for x in column)))
    for layers in (38,40):
        totals=[]
        for kernel in ('lx_nz8_up','lx_tokdown'):
            values=[d for s,k,d in positions if kernel in k and (layers==40 or s=='track')]
            assert len(values)==layers and min(values)>0
            totals.append(sum(values)/1000)
        size=layers*36*5120*(576+320)//2
        print('TP8 target',layers,'W1 / W2 ms',*[round(v,6) for v in totals],
              'total',round(sum(totals),6),'INT4 bytes per step counting all slots',size)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    a=ap.parse_args()
    def results(prefix):
        return list(map(json.loads,(a.root/(prefix+'check.jsonl')).read_text().splitlines()))
    check_paged_reference(results('paged'))
    check_sparse_reference(results('sparse'))
    rotated=results('inverse')
    assert len(rotated)==10 and all(x['rotate'] is True for x in rotated)
    check_paged_reference(rotated[:4])
    check_sparse_reference(rotated[4:])
    adds=results('add')
    assert [(t['t'],t['mode']) for t in adds]==[(6,1),(6,3),(5,1),(5,3)]
    for a0 in adds:
        assert a0['checked']==196*a0['t']*5120 and a0['repeats']==64
        assert len(a0['us'])==2 and all(len(v)==64 for v in a0['us'])
        assert all(math.isfinite(t) and t>0 for v in a0['us'] for t in v)
        assert a0['medians']==list(map(median,a0['us']))
    meta='meta910,engram910,scan910'
    dyn=meta+',dynamic910'
    check_rejection_pair(a.root,'ep',PAGED_EP,dyn)
    check_rejection_pair(a.root,'tp',DUAL_TP,dyn)
    check_projection_scope(a.root)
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
    for n,ref,layout,tests in [
        (1,'tpnative1','native',[('tpdual1',FUSED_WKV_TP),('tppage1',FUSED_WKV_TP)]),
        (2,'tpnative2','native',[('tpfull2',FUSED_WKV_TP),('tpdual2',FUSED_WKV_TP),
                                 ('tppd2',FUSED_WKV_TP),('tpfx2',FUSED_WKV_TP)]),
        (1,'eprej1','native-ep',[('eppr1',FUSED_WKV_EP),('epfxr1',FUSED_WKV_EP),
                                 ('eppgrej1',PAGED_EP),('epaddrej1',ADD_EP)]),
        (1,'tprej1','native',[('tpdqrej1',DUAL_TP),('tpaddrej1',ADD_DQ)]),
        (2,'native2','native-ep',[('eppg2',PAGED_EP)]),
        (2,'tpnative2','native',[('tppg2',PAGED_TP),('tpdq2',DUAL_TP)])]:
        reject='rej' in ref
        def check_requests(name,profile):
            path=a.root/(name+'.jsonl')
            h,_=read(path,n,profile,'' if name==ref else dyn,reject=reject)
            with path.open() as f:
                return h,[x['counters'] for x in map(json.loads,f) if x['kind']=='timing']
        baseline=check_requests(ref,layout)
        for name,profile in tests:
            assert check_requests(name,profile)==baseline,(ref,name,'tokens or acceptance differ')
            check_paged_trace(a.root,name,profile,n)
            if name in ('eppg2','tppg2','tpdq2','tpdqrej1','epaddrej1','tpaddrej1'):
                check_paged_trace(a.root,name,profile,n,long=True)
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
