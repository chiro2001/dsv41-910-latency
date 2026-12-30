"""Build one local, reviewable JSON from an existing benchmark or model-free probe."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import tempfile

from comm910 import WORLDS
import report
from weights import require

SCHEMA='dsv41-910-feedback-v1'
SETTINGS=('lengths','context','memory','repeat','tokens','temperature','seed','diagnose','operators','rank_trace','record_routes','paired_dummy','a3_ep_allgather')
GRID=('physical','effective','grid','w1_blocks','w2_blocks','shared_up_blocks','shared_down_blocks',
      'w1_mode','w2_mode','target','draft')
COMMS=('world','repeats','reduces','mean_ms','p50_ms','p95_ms','us_per_call','compute_ms','combined_ms',
       'added_ms','exact_elements','fp_replay_stable','fp_ranks_equal','fp_max_abs',
       'spaced_fp_replay_stable','spaced_fp_ranks_equal','same_result_with_compute','spaced_fp_max_abs',
       'fp_ref_mismatches','spaced_fp_ref_mismatches')


def numbers(obj):
    """Preserve numeric results only. Never copy an arbitrary scalar string."""
    if obj is None or type(obj) in (bool,int):
        return obj
    if type(obj) is float and math.isfinite(obj):
        return obj
    if isinstance(obj,list):
        return [numbers(v) for v in obj]
    if isinstance(obj,dict):
        require(all(re.fullmatch(r'[a-zA-Z0-9_]+',k) for k in obj),'Invalid metric name')
        return {k:numbers(v) for k,v in obj.items()}
    raise ValueError('Non-numeric benchmark metric')


def fields(obj,keys):
    return {k:numbers(obj[k]) for k in keys if k in obj}


def communication(path,world=8):
    from comm910 import check_precision, summarize
    rows=json.loads(path.read_text())
    require(world in WORLDS,'Invalid communication group size')
    if world!=8:
        require(len(rows)==4 and [r['mode'] for r in rows] in
                (['inherit',m,m,'inherit'] for m in ('default','aiv')),
                'Partial groups require both directions of the expansion comparison')
    if len(rows)==6:
        return [dict(mode=r['mode'],consistent_across_passes=ok,**fields(r,COMMS))
                for r,ok in zip(rows,check_precision(rows))]
    require(len(rows) in (2,4),'Missing communication passes')
    result=[]
    for row in rows:
        mode=row['mode']
        require(mode in ('inherit','aiv','default','deterministic') and row['world']==world,
                'Unexpected communication rank count')
        require(summarize(row['ranks'],world,row['repeats'],mode)==row,'Invalid communication summary')
        result.append(dict(mode=mode,**fields(row,COMMS)))
    return result


def micro(path):
    import micro910
    report=micro910.read(path)
    cfg=report['config']
    return dict(kind='micro',soc=cfg['soc'],revision=cfg['revision'],micro=report)


def quick(dirs):
    """Recompute all ranks from the numeric samples, without serializing local paths."""
    import quick910
    require(1<=len(dirs)<=4,'Choose one to four quick-check directories')
    require(len({p.resolve() for p in dirs})==len(dirs),'Repeated quick-check directory')
    header=None
    nodes=None
    passes=[]
    checks=[]
    for p in dirs:
        row=json.loads((p/'quick.json').read_text())
        rev=row.pop('revision')
        require(re.fullmatch(r'[0-9a-f]{7,40}(-dirty)?',rev),'Expected a Git revision')
        world=row['world']
        require(type(world) is int and world in (2,4,8),'Invalid rank count')
        host_path=row.get('host_path',False)
        require(type(host_path) is bool,'Invalid quick-check mode')
        mode=row.get('ep_chain')
        expected=quick910.collect(p,world,row['soc'],host_path,mode)
        require(row==expected,'Summary differs from the rank measurements')
        current=dict(kind='quick',soc=row['soc'],world=world,revision=rev,
                     unit='us',replays=quick910.REPEATS)
        if host_path:current['host_path']=True
        if 'host_nodes' in expected:
            plans=expected['host_nodes'],expected.get('cross_nodes')
            if nodes is not None:
                require(nodes==plans,'Mixed quick-check CPU node plans')
            nodes=plans
            current['cpu_bound']=nodes[0][0] is not None
            if nodes[1] is not None:current['host_cross']=True
            # Export the pin/registration evidence, never the machine's
            # topology, VMA details, raw paths, or driver addresses.
            flags=[]
            for i in range(world):
                buffers=json.loads((p/f'probe-{i}.json').read_text())['buffers']
                fields={}
                for label,info in buffers.items():
                    obs={k:info[k] for k in ('pinned','registered','device_table') if k in info}
                    require(all(v is None or type(v) is bool for v in obs.values()),
                            'Invalid buffer flag')
                    fields[label]=obs
                flags.append(fields)
            checks.append(flags)
        if expected.get('host_register'):current['host_register']=True
        if 'stage_version' in expected:current['stage_version']=expected['stage_version']
        if mode:current['ep_chain']=mode
        require(header is None or current==header,'Mixed quick-check runs')
        header=current
        passes.append(numbers(expected['cases']))
    if checks:header['pin_status']=checks
    return dict(header,passes=passes)


def route_packet(root,profile):
    from route_data import inspect_samples
    plan=json.loads((root/'plan.json').read_text())
    require(plan.get('weights','real')=='real' and plan.get('checkpoint',{}).get('weights','real')=='real',
            'Dummy routes cannot stand in for real-weight traces. Use aggregate metrics.')
    require(plan.get('record_routes') is True and profile in report.PROFILES and
            profile in plan['profiles'] and plan['soc'] in ('a2','a3'), 'Choose a recorded profile')
    revision=plan.get('image_revision') or plan['revision']
    require(re.fullmatch(r'[0-9a-f]{7,40}(-dirty)?',revision),'Need the benchmark image revision')
    lengths=plan['lengths']
    require(all(type(n) is int and 16<=n<=16384 for n in lengths),'Invalid lengths')
    labels,stats=inspect_samples(root/profile/'routes.json',profile,lengths)
    require(all(all(entry['agreement'].values()) for entry in stats.values()),
            'Route IDs differ across ranks. Export only the aggregate benchmark.')
    return dict(soc=plan['soc'],revision=revision,kind='routes',profile=profile,
                settings=fields(plan,SETTINGS),world=8,samples=labels)


def benchmark(root,selected=None):
    plan=json.loads((root/'plan.json').read_text())
    groups=plan['profiles'] if selected is None else selected
    require(groups and len(set(groups))==len(groups) and set(groups)<=set(plan['profiles'])<=set(report.PROFILES),
            'Unknown or repeated profile')
    soc=plan['soc']
    require(soc in ('a2','a3') and plan['draft'] in ('graph','eager'),'Unexpected benchmark settings')
    revision=plan.get('image_revision') or plan['revision']
    require(re.fullmatch(r'[0-9a-f]{7,40}(-dirty)?',revision),'Need the benchmark image revision')
    # Recompute the audit in a fresh directory. Even a rejected comparison is
    # useful evidence. Only the explicit numerical validation failure is allowed.
    with tempfile.TemporaryDirectory(prefix='dsv41-audit-') as tmp:
        work=Path(tmp)
        for name in ('plan.json','check',*groups):
            (work/name).symlink_to((root/name).resolve(strict=True))
        with redirect_stdout(io.StringIO()):
            try:
                report.report(work,selected,audit=True)
            except ValueError as e:
                if not str(e).startswith('Greedy canary mismatch, replay mismatch or measured greedy mismatch:'):
                    raise
        stem='audit' if selected is None else 'audit-'+'-'.join(groups)
        audit=json.loads((work/(stem+'.json')).read_text())
        note=(work/(stem+'.operators.md')).read_text() if plan.get('operators') else None

    mode=plan.get('hccl_mode','inherit')
    require(mode in ('inherit','default','aiv','deterministic'),'Unsupported HCCL mode')
    out=dict(soc=soc,revision=revision,kind='bench',draft=plan['draft'],hccl_mode=mode,
             sum_method=audit['sum_method'],
             settings=fields(plan,SETTINGS),tp8_w2_k=numbers(audit.get('tp8_w2_k')),
             profiles={},comparisons={},failed_comparisons=audit['failed_comparisons'])
    if 'engram_nodes' in plan:
        out['settings']['engram_allocation_ranks']=[i for i,v in enumerate(plan['engram_nodes']) if v is not None]
    if audit.get('weights')=='dummy':
        out.update(weights='dummy',performance_only=True,engram_buckets=audit['engram_buckets'])
    if 'evaluation_count' in audit:
        out['evaluation_count']=audit['evaluation_count']
    for profile in groups:
        item=dict(metrics=numbers(audit['profiles'][profile]))
        for key in ('loaded_s','wo_native_fallback','paged_native_fallback','diagnostics','route_load'):
            if profile in audit.get(key,{}):
                item[key]=numbers(audit[key][profile])
        if profile in audit.get('expert_grids',{}):
            item['grid']=[fields(v,GRID) for v in audit['expert_grids'][profile]]
        if plan.get('rank_trace'):
            item['rank_trace']={}
            for length in plan['lengths']:
                f=root/profile/'operators'/str(length)/'ranks.json'
                item['rank_trace'][str(length)]=numbers(json.loads(f.read_text()))
        out['profiles'][profile]=item
    for key,x in audit['comparisons'].items():
        item=numbers({k:v for k,v in x.items() if k!='unstable_profiles'})
        if 'unstable_profiles' in x:
            require(set(x['unstable_profiles'])<=set(groups),'Unknown replay group')
            item['unstable_profiles']=x['unstable_profiles']
        out['comparisons'][key]=item
    if note:
        # Text regenerated by operators.feedback from fixed labels and numbers.
        out['operator_table']=note
    out['lowest_observed_step']={}
    for length in map(str,plan['lengths']):
        best=min(groups,key=lambda p:out['profiles'][p]['metrics'][length]['mean_ms'])
        out['lowest_observed_step'][length]=best
    return out


def brief(packet):
    """Select comparable aggregates after the full local audit, including any failures."""
    require(packet['kind']=='bench','Brief output requires a model benchmark')
    out={k:v for k,v in packet.items() if k not in ('profiles','operator_table')}
    out.update(detail='brief',profiles={})
    for profile,src in packet['profiles'].items():
        dst=out['profiles'][profile]=fields(src,('loaded_s','wo_native_fallback','paged_native_fallback'))
        if 'grid' in src:
            grids=src['grid']
            dst['grid']=grids[:1] if all(g==grids[0] for g in grids) else grids
        if 'diagnostics' in src:
            diag=src['diagnostics']
            dst['diagnostics']=fields(diag,('unstable_lengths','first_unstable_token'))
            dst['diagnostics']['event_mean_ms']={
                n:{key:mean(r[key] for r in row['ranks']) for key in
                   ('cycle_ms','before_target_ms','target_graph_ms','between_ms',
                    'draft_graph_ms','draft_propose_ms','after_draft_ms') if key in row['ranks'][0]}
                for n,row in diag['event_times'].items()}
            workers={n:row['worker'] for n,row in diag['event_times'].items() if 'worker' in row}
            if workers:
                dst['diagnostics']['worker']=workers
        dst['metrics']={}
        for n,row in src['metrics'].items():
            item=dst['metrics'][n]=fields(row,(
                'samples','mean_ms','p50_ms','p95_ms','decode_tps','mean_tokens_per_step','normalized_tps',
                'accepted','drafts','slow_rank','peak_gib'))
            if 'rank_trace' not in src:
                item.update(fields(row,('ttft_ms','edge_mean')))
            for key,reduce in (('min_sampled_device_free_gib',min),('peak_reserved_gib',max)):
                if all(key in r for r in row['memory_by_rank']):
                    item[key]=reduce(r[key] for r in row['memory_by_rank'])
        if 'route_load' in src:
            dst['route_load']={}
            for n,load in src['route_load'].items():
                stats=dst['route_load'][n]=fields(load,('steps','agreement'))
                for tag in ('target','draft'):
                    stats[tag]=fields(load[tag],('mean_unique_per_owner','mean_busiest_unique','mean_busiest_slots'))
        if 'rank_trace' in src:
            dst['rank_trace']={}
            for n,trace in src['rank_trace'].items():
                stats=dst['rank_trace'][n]=fields(trace,('world','cycles'))
                stats['sections']={k:fields(trace['sections'][k],(
                    'mean_gap_ms','spread_ms','mean_reduce_ms','longest_gap_counts'))
                    for k in ('all','target_ffn')}
    return out


def accuracy(packet,results):
    """Attach operator-provided GSM8K counts. They never change the latency audit."""
    require(packet['kind']=='bench','Accuracy applies only to model benchmark packets')
    require(packet.get('weights','real')=='real' and not packet.get('performance_only'),
            'Accuracy requires real weights')
    counts={}
    for s in results:
        match=re.fullmatch(r'([a-z0-9-]+)=([0-9]{1,5})/([0-9]{1,5})',s)
        require(match and match[1] in packet['profiles'] and match[1] not in counts,
                'Expected a unique completed group and GSM8K counts, such as native-ep=198/200')
        correct,total=map(int,match.groups()[1:])
        require(0<=correct<=total and total>0,'Invalid correct/total counts')
        counts[match[1]]=dict(correct=correct,total=total)
    packet['reported_gsm8k']=counts


def write(packet,dest,round_id,assessment):
    require(type(round_id) is int and 0<=round_id<=99999,'Invalid round number')
    require(assessment in ('observe','retest','rollback','review'),'Unknown assessment')
    date=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    body=dict(schema=SCHEMA,round=round_id,created_utc=date,assessment=assessment,**packet)
    compact=body['kind'] in ('routes','comm','micro','quick') or body.get('detail')=='brief'
    opts=dict(separators=(',',':')) if compact else dict(indent=2)
    data=(json.dumps(body,ensure_ascii=False,allow_nan=False,sort_keys=True,**opts)+'\n').encode()
    require(len(data)<16*1024*1024,'Reduce the number of profiles in this packet')
    digest=hashlib.sha256(data).hexdigest()
    label=body['kind']
    if label=='micro':
        cfg=body['micro']['config']
        label+='-'+cfg['suite']
        if 'layers' in cfg:
            label+='-l'+str(cfg['layers'])
    file=dest/f'dsv41-910-{body["soc"]}-r{round_id}-{label}-{date}-{digest[:12]}.json'
    dest.mkdir(parents=True,exist_ok=True)
    with os.fdopen(os.open(file,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as stream:
        stream.write(data)
    print(file,len(data),'bytes','sha256',digest)
    print('Review this file before sharing through your approved channel.')
    if body.get('failed_comparisons'):
        print('Numerical checks failed. Do not describe rejected comparisons as validated gains.')
    return file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--run',type=Path,help='bench8 output directory')
    src.add_argument('--quick',type=Path,nargs='+',help='one or more quick-check directories')
    src.add_argument('--micro',type=Path,help='standalone micro.json, no checkpoint required')
    src.add_argument('--comm',type=Path,help='comm-check output comm.json')
    p.add_argument('--soc',choices=('a2','a3'),help='required for communication only')
    p.add_argument('--comm-world',type=int,choices=WORLDS,help='expected ranks for --comm (default 8)')
    p.add_argument('--route-profile',choices=report.PROFILES,
                   help='separately export reindexed load labels for one approved benchmark profile')
    p.add_argument('--profiles',help='comma-separated completed groups to export from a partial run')
    p.add_argument('--brief',action='store_true',help='keep aggregate model metrics and audit failures only')
    p.add_argument('--round',type=int,required=True)
    p.add_argument('--gsm8k',action='append',metavar='GROUP=CORRECT/TOTAL',
                   help='optional operator-reported counts for one completed group. Repeat for each group')
    p.add_argument('--assessment',choices=('observe','retest','rollback','review'),default='observe')
    p.add_argument('--dest',type=Path,default=Path('runs/feedback'))
    a=p.parse_args()
    if a.comm_world is not None and not a.comm:
        p.error('--comm-world requires --comm')
    if a.brief and (not a.run or a.route_profile):
        p.error('--brief requires --run without --route-profile')
    if a.quick:
        if a.profiles or a.route_profile or a.soc or a.gsm8k:
            p.error('Use --quick without model, accuracy or communication options')
        body=quick(a.quick)
    elif a.micro:
        if a.profiles or a.route_profile or a.soc or a.gsm8k:
            p.error('Use --micro without model, accuracy or communication options')
        body=micro(a.micro)
    elif a.run:
        if a.soc:p.error('The benchmark already records the device series')
        if a.profiles and a.route_profile:p.error('Choose a benchmark or a route sample, not both')
        body=(route_packet(a.run,a.route_profile) if a.route_profile else
              benchmark(a.run,a.profiles.split(',') if a.profiles else None))
    else:
        if not a.soc or a.profiles or a.route_profile:p.error('--comm requires --soc and no --profiles')
        body=dict(soc=a.soc,kind='comm',passes=communication(a.comm,a.comm_world or 8))
    if a.brief:
        body=brief(body)
    if a.gsm8k:
        accuracy(body,a.gsm8k)
    write(body,a.dest,a.round,a.assessment)


if __name__=='__main__':
    main()
