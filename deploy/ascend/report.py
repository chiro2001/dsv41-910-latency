"""Validate TP8 traces and recompute decode statistics with the Python stdlib."""
import json
import math
from statistics import mean, median

from board import classify
from weights import DUMMY_BUCKETS, DUMMY_ROWS, require

AUX_TP = 'fast-qb-wo-nz-draft-aux'
AUX_EP = 'fast-qb-wo-stream-aux-ep'
W8_TP = 'fast-qb-wo-nz-draft-aux-w8'
W8_EP = 'fast-qb-wo-stream-aux-w8-ep'
WKV_TP = W8_TP + '-wkv'
WKV_EP = 'fast-qb-wo-stream-aux-w8-wkv-ep'
FUSED_TP = 'fast-qb-wo-fused'
FUSED_EP = FUSED_TP + '-ep'
FUSED_WKV_TP = FUSED_TP + '-wkv'
FUSED_WKV_EP = FUSED_WKV_TP + '-ep'
PAGED_TP = 'fast-qb-wo-paged'
PAGED_EP = PAGED_TP + '-ep'
DUAL_TP = PAGED_TP + '-dq'
SPARSE_TP = 'fast-qb-wo-sparse'
SPARSE_EP = SPARSE_TP + '-ep'
SPARSE_DQ = SPARSE_TP + '-dq'
INVERSE_TP = 'fast-qb-wo-inverse'
INVERSE_EP = INVERSE_TP + '-ep'
INVERSE_DQ = INVERSE_TP + '-dq'
ADD_TP = 'fast-qb-wo-add'
ADD_EP = ADD_TP + '-ep'
ADD_DQ = ADD_TP + '-dq'
REUSE_DQ = 'fast-qb-wo-reuse-dq'
CORE_DQ = 'fast-qb-wo-core-dq'
CORE_EP = 'fast-qb-wo-core-ep'
OVERLAP_EP = 'fast-qb-wo-overlap-ep'
OVERLAP_DQ = 'fast-qb-wo-overlap-dq'
TAIL_EP = 'fast-qb-wo-tail-ep'
TAIL_DQ = 'fast-qb-wo-tail-dq'
TAIL_PROFILES = (TAIL_EP, TAIL_DQ)
TP_OVERLAP = (OVERLAP_DQ, TAIL_DQ)
EP_OVERLAP = (OVERLAP_EP, TAIL_EP)
EP_GRIDS = (CORE_EP, *EP_OVERLAP)
CORE_PROFILES = (CORE_DQ, *TP_OVERLAP, *EP_GRIDS)
REUSE_PROFILES = (REUSE_DQ, *CORE_PROFILES)
ADD_PROFILES = (ADD_TP, ADD_EP, ADD_DQ, *REUSE_PROFILES)
INVERSE_PROFILES = (INVERSE_TP, INVERSE_EP, INVERSE_DQ, *ADD_PROFILES)
DUAL_PROFILES = (DUAL_TP, SPARSE_DQ, INVERSE_DQ, ADD_DQ, REUSE_DQ, CORE_DQ, *TP_OVERLAP)
SPARSE_PROFILES = (SPARSE_TP, SPARSE_EP, SPARSE_DQ, *INVERSE_PROFILES)
PAGED_PROFILES = (PAGED_TP, PAGED_EP, DUAL_TP, *SPARSE_PROFILES)
SPARSE_CHECKS = 38*6*8*512*4
PAGED_CHECKS = (40*6+3*5)*8*512*4
BOUNDARY_PROFILES = (FUSED_TP, FUSED_EP, FUSED_WKV_TP, FUSED_WKV_EP, *PAGED_PROFILES)
WKV_PROFILES = (WKV_TP, WKV_EP, FUSED_WKV_TP, FUSED_WKV_EP, *PAGED_PROFILES)
W8_PROFILES = (W8_TP, W8_EP, *WKV_PROFILES, FUSED_TP, FUSED_EP)
AUX_PROFILES = (AUX_TP, AUX_EP, *W8_PROFILES)
NZ_DRAFT = ('nz-draft', 'fast-qb-wo-nz-draft', AUX_TP, W8_TP, WKV_TP, FUSED_TP, FUSED_WKV_TP,
            PAGED_TP, DUAL_TP, SPARSE_TP, SPARSE_DQ, INVERSE_TP, INVERSE_DQ, ADD_TP, ADD_DQ, REUSE_DQ, CORE_DQ, *TP_OVERLAP)
NZ_PROFILES = ('nz', 'fast-qb-wo-nz', *NZ_DRAFT)
STREAM_PROFILES = ('stream-ep', 'fast-qb-stream-ep', 'fast-qb-wo-stream-ep', AUX_EP, W8_EP, WKV_EP,
                   FUSED_EP, FUSED_WKV_EP, PAGED_EP, SPARSE_EP, INVERSE_EP, ADD_EP, *EP_GRIDS)
PROFILES = (*NZ_PROFILES, *STREAM_PROFILES, 'native', 'fast', 'fast-qb', 'fast-qb-wo', 'native-ep', 'fast-ep', 'fast-qb-ep', 'fast-qb-wo-ep')
DRAFTS = 'vllm:spec_decode_num_drafts'
PROPOSED = 'vllm:spec_decode_num_draft_tokens'
ACCEPTED = 'vllm:spec_decode_num_accepted_tokens'


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def ranks(items, *, physical=8):
    require(physical in (1, 2, 4, 8) and sorted(x['rank'] for x in items) == list(range(physical)),
            'Missing or duplicate TP8 rank')
    return sorted(items, key=lambda x: x['rank'])


def check_bitmap(row, mode):
    """Check the captured 40-layer chain and optional replay audits on each rank."""
    require(mode in ('check', 'on'), 'Invalid T6 bitmap mode')
    keys = {'score', 'ids', 'calls', 'consume', 'idx', 'tags', 'scale', 'mid'}
    for rank in ranks(row['details']):
        proof = rank['hooks'].get('bitmap910', {})
        capture = proof.get('captures', {})
        count = capture.get('produce', 0)
        require(proof.get('mode') == mode and proof.get('layers') == 40
                and count > 0 and count % 40 == 0 and count == capture.get('consume'),
                'Incomplete T6 bitmap capture')
        values = proof.get('audit')
        if mode == 'on':
            require(values == {}, 'Unexpected reference work in timed T6 bitmap run')
        else:
            require(isinstance(values, dict) and values.keys() == keys and values['calls'] > 0
                    and all(values[k] == 0 for k in keys - {'calls'}), 'Invalid T6 bitmap audit')


def check_fast8(row, mode, schedule='base'):
    require(schedule in ('base','index','merge','both','grouped','pipeline','gather'), 'Unknown fast8 schedule')
    require(mode in ('check','on'), 'Invalid fast8 mode')
    for rank in ranks(row['details']):
        hooks = rank['hooks']
        gate = hooks.get('gate8', {})
        join = hooks.get('join8', {})
        peer = hooks.get('peer8', {})
        require(gate.get('captures') == dict(launch=120,take=120)
                and join.get('layers') == 30 and join.get('auxiliary') == 3,
                'Incomplete fast8 fusion')
        require((peer.get('t6'),peer.get('t5')) == (243,7)
                and peer.get('errors') == peer.get('diff') == 0, 'Invalid peer sum')
        audited = mode == 'check'
        if schedule=='gather':
            wire = hooks.get('wire8', {})
            require(wire.get('captures')==dict(engram=6,projection=1,logits=1)
                    and wire.get('errors')==wire.get('diff')==0
                    and (wire.get('calls',-1)>0 if audited else wire.get('calls')==0),
                    'Invalid gather coverage or data')
        else:
            require('wire8' not in hooks, 'Undeclared gather')
        require(peer.get('groups',[1,1]) == ([7,4] if schedule in ('grouped','pipeline','gather') else [1,1]),
                'Incorrect publication groups')
        require(peer.get('merged',0) == (120 if schedule in ('both','merge','grouped','pipeline','gather') else 0),
                'Incomplete W2 peer fusion')
        if schedule in ('index','both','grouped','pipeline','gather'):
            index = hooks.get('ix1', {})
            require(index.get('captures') == {'1':2,'2':8,'3':3}, 'Invalid index capture count')
            stats = index.get('audit')
            if audited:
                # Prefix-only graphs can legitimately skip the entire indexer.
                keys = ('meta','qli','sorted','lengths','positions','counts')
                require(isinstance(stats,dict) and all(stats.get(k)==0 for k in keys)
                        and stats.get('calls',-1) >= 0
                        and (row['prompt'] <= 1025 or stats['calls']>0), 'Invalid index audit')
            else:
                require(stats == {}, 'Unexpected index reference in timed run')
        else:
            require('ix1' not in hooks, 'Undeclared index worker')
        if schedule in ('pipeline','gather'):
            pipe = hooks.get('pipeline', {})
            layers = {str(i):3 if i<=20 else 2 for i in (2,8,14,20,24,28,32,36)}
            require(pipe.get('captures')==layers, 'Missing index pipeline captures')
            stats = pipe.get('audit')
            if audited:
                keys = ('qi qs query quant scale weights key_norm key_rope key_quant key_scale long_rope '
                        'key_saved scale_saved long_saved c2_wkv c2_gate head_raw norm512 pool_value '
                        'pool_state pool_inv weight_block').split()
                require(isinstance(stats,dict) and all(stats.get(k)==0 for k in keys),
                        'Index projection or cache mismatch')
                n = stats.get('published',-1)
                h = stats.get('head_calls',-1)
                require(n>0 and n%4==0 and stats.get('norm_calls')==n and
                        stats.get('c2_calls')==stats.get('pool_calls')==3*n//4 and
                        h==stats.get('weight_calls') and h>=0 and (row['prompt']<=1025 or h>0),
                        'Incomplete index pipeline audit')
            else:
                require(stats=={}, 'Unexpected index pipeline audit')
        else:
            require('pipeline' not in hooks, 'Undeclared index pipeline')
        require(peer.get('calls',-1)>0 if audited else peer.get('calls')==0, 'Missing peer audit')
        for op, keys in [(gate, 'tokens nr y post comb pre logits scores raw q s'),
                         (join, 'residual y post comb pre q kv attention auxiliary')]:
            proof = op.get('audit')
            if audited:
                require(isinstance(proof, dict) and proof.get('calls',0)>0
                        and all(proof.get(k)==0 for k in keys.split()), 'Invalid fast8 audit')
            else:
                require(proof == {}, 'Unexpected reference work in timed fast8 run')
        if audited:
            # Each T6 replay visits 40 gates, 30 attention groups and 81 sums.
            # T5 can run a different number of times and contributes 7 sums.
            steps, remainder = divmod(gate['audit']['calls'], 40)
            if schedule in ('pipeline','gather'):
                require(stats['published']==4*steps and stats['head_calls']==index['audit']['calls'],
                        'Index pipeline replay count mismatch')
            draft_sums = peer['calls'] - 81 * steps
            require(not remainder and join['audit']['calls'] == 30 * steps
                    and draft_sums >= 0 and draft_sums % 7 == 0, 'Incomplete fast8 replay')
            if schedule=='gather':
                require(wire['calls']==2*(steps+draft_sums//7), 'Missing gather replays')


def check_stream(item, rank, profile, *, run=False, draft='graph'):
    stats = item.get('stream_ep', {})
    if profile not in STREAM_PROFILES:
        require(not stats, f'Unexpected local EP8 worker on rank {rank}')
        return
    for role, count in (('target', 40), ('draft', 3)):
        data = stats.get(role, {})
        require(data.get('validated') == count and data.get('owners') == [rank],
                f'Incomplete {role} EP8 validation or wrong owner on rank {rank}, {data}')
        if run:
            require(data.get('seen') == count and (role == 'draft' and draft == 'eager'
                                                  or data.get('captured') == count),
                    f'Incomplete {role} EP8 coverage on rank {rank}, {data}. '
                    'The stream worker requires AllGather with contiguous EP8 ownership.')


def check_inspection(inspection, profile, soc, w2_k=None, hccl_env=None, sum_method='native', engram_nodes=None,
                     *, physical=8):
    if engram_nodes is not None:
        require(isinstance(engram_nodes,list) and len(engram_nodes)==8 and
                any(v is not None for v in engram_nodes) and all(
                    v is None or type(v) is int and 0<=v<100000 for v in engram_nodes),'Invalid Engram placement')
    if w2_k is None:
        w2_k = 2304 if profile.endswith('-ep') else 288
    require(w2_k in ((2304,) if profile.endswith('-ep') else (288, 320)), 'Unexpected W2 physical K')
    for item in ranks(inspection, physical=physical):
        if engram_nodes is not None or 'engram_placement' in item:
            from placement910 import check_allocations
            check_allocations(item,engram_nodes)
        rank = item['rank']
        if hccl_env is not None:
            require(item.get('hccl_env')==hccl_env,f'Unexpected worker HCCL environment on rank {rank}')
        if sum_method not in ('native','gather','fp32'):
            raise ValueError('Unknown hidden sum method')
        hidden=None if sum_method=='native' else dict(method=sum_method,world=8,t5=7,
                                                       t6=243 if profile in AUX_PROFILES else 81)
        require(item.get('hidden_sum')==hidden, f'Hidden sum coverage mismatch on rank {rank}')
        check_stream(item, rank, profile)
        require(classify(item['chip']) == soc, f'Unexpected chip on rank {rank}')
        require('dspark' in item['speculator'].lower(), f'DSpark missing on rank {rank}')
        pad = item.get('w2_pad', {})
        if w2_k == 320:
            require(pad.get('layers') == 43 and pad.get('rows'), f'W2 padding incomplete on rank {rank}')
        else:
            require(not pad.get('layers'), f'Unexpected W2 padding on rank {rank}')
        nz = item.get('nz8', {})
        if profile in NZ_PROFILES:
            require(nz.get('validated') == 40 and nz.get('widths') == [w2_k],
                    f'Incomplete NZ validation or wrong W2 layout on rank {rank}')
        else:
            require(not nz, f'Unexpected NZ worker on rank {rank}')
        d = item.get('nz5', {})
        if profile in NZ_DRAFT:
            require(d.get('validated') == 3 and d.get('widths') == [w2_k],
                    f'Incomplete draft NZ validation or wrong W2 layout on rank {rank}')
        else:
            require(not d, f'Unexpected draft NZ worker on rank {rank}')
        for role, experts in (('target', 384), ('draft', 128)):
            expected = experts // 8 if profile.endswith('-ep') else experts
            weights = item[role]['weights']
            width = 2304 if profile.endswith('-ep') else 288
            for k, dims in (('w13_weight', [expected, 5120, width // 4]),
                            ('w2_weight', [expected, w2_k, 640])):
                _, shape, dtype = weights.get(k, (None, [], None))
                require(dtype == 'torch.int32' and shape == dims,
                        f'Unexpected packed W4 {role} {k} rank {rank}: {shape} {dtype}, '
                        f'expected {dims} int32')


def check_expert_grid(grid,ep=False,overlap=False):
    request = grid.get('request')
    p, e = grid.get('physical',[]), grid.get('effective',[])
    require(len(p)==len(e)==2 and all(type(x) is int and type(y) is int and 0 < y <= x
                                     for x,y in zip(p,e)) and request in ('auto','20','24'),
            'Invalid expert grid resources')
    auto = 24 if e[0]>=24 and e[1]>=48 else 20
    selected = auto if request=='auto' else int(request)
    if ep:
        target = [128,512,0,4,4] if selected==20 else [128,512,6,4,4]
        draft = [256,256,2,2,5] if selected==20 else [192,256,6,2,4]
        require(grid.get('grid')==selected and grid.get('target')==target and grid.get('draft')==draft,
                'Incorrect EP8 expert grid')
        return None
    expected = (18,32,20,10) if selected==20 else (24,12,24,3)
    if overlap:
        expected = (18,32,*expected[2:])
        side = (2,2) if selected==20 else (6,5)
    else:
        side = (None,None)
    require((grid.get('shared_up_blocks'),grid.get('shared_down_blocks'))==side,
            'Incorrect shared expert grid')
    require(grid.get('grid')==selected and
            tuple(grid.get(k) for k in ('w1_blocks','w1_mode','w2_blocks','w2_mode'))==expected,
            'Incorrect W1/W2 expert grid')
    return expected[1]


def check_wo(item, profile, draft):
    hooks = item['hooks']
    layers = hooks.get('wo8_layers', {})
    paths = layers.get('paths')
    total = sum(layers.get('layouts', {}).values())
    for side in ('a', 'b'):
        name = 'wo_' + side
        seen = hooks.get(name, [])
        capture = hooks.get(name + '_capture', [])
        if not profile.startswith('fast-qb-wo'):
            require(not seen and not capture and not total, f'Unexpected {name} on rank {item["rank"]}')
            continue
        if paths is None:  # Earlier builds never allowed a native fallback.
            require(6 in seen and 6 in capture, f'{name} missing from T6 graph on rank {item["rank"]}')
            require(40 <= layers.get(side+'6', 0) <= total, 'Incomplete T6 Wo coverage')
            continue
        allowed = {'c','d','e','g','native'} if side == 'a' else {'b','f','native'}
        for t, need in [(6, 40), (5, 3 if draft == 'graph' else 0)]:
            key = side + str(t)
            counts = paths.get(key, {})
            require(set(counts) <= allowed and all(type(v) is int and v > 0 for v in counts.values()),
                    f'Invalid Wo variant counts for {key}')
            n = sum(counts.values())
            native = counts.get('native', 0)
            require(need <= n <= total and n - native == layers.get(key) and
                    native <= layers.get('rejected', {}).get(key, 0) <= total,
                    f'Incomplete T{t} Wo coverage on rank {item["rank"]}, layers {layers}')
            require((t in capture) == (n > native) and (n == native or t in seen),
                    f'{name} missing from T{t} graph on rank {item["rank"]}')


def account_paged_fallback(expected, paged):
    """Keep a complete layer budget, including all-native families."""
    failed = paged['rejected']
    require(isinstance(failed, dict) and failed and set(failed) <= {'t5', 't6', 'c1', 'c2'},
            'Invalid paged attention rejection list')
    native = {}
    for family, detail in failed.items():
        layers = expected[family]
        t = 5 if family == 't5' else 6
        compressed = family in ('c1', 'c2')
        require(isinstance(detail, dict) and set(detail) ==
                {'layer', 'sparse', 'rotate', 'count', 'first', 'end', 'max_abs'},
                'Invalid paged attention rejection record')
        first = detail['first']
        sparse = detail['sparse']
        valid_ends = {'t5': (5,133,260,2048), 't6': (6,133,260,2048),
                      'c1': (6,133,321,512), 'c2': (6,259,642,1025)}
        if sparse is True and compressed:
            limit = 512 if family == 'c1' else 1024
            valid_ends[family] = (limit,limit+1,2048,2559)
        require(type(sparse) is bool and (not sparse or (compressed and 'sparse_checked' in expected))
                and detail['rotate'] is ('inverse' in expected)
                and type(detail['layer']) is int and 0 <= detail['layer'] < layers
                and type(detail['end']) is int and detail['end'] in valid_ends[family]
                and type(detail['count']) is int and 0 < detail['count'] <= t*8*512
                and isinstance(first, list) and len(first) == 3
                and all(type(i) is int and 0 <= i < bound for i, bound in zip(first, (t,8,512)))
                and type(detail['max_abs']) in (int, float) and 0 < detail['max_abs'] < math.inf,
                f'Invalid paged attention disagreement for {family}')
        native[family] = layers
        expected[family] = 0
        expected['checked'] -= layers*t*8*512*4
        if 'inverse' in expected:
            expected['inverse'] -= layers
        if compressed and 'sparse_checked' in expected:
            expected['sparse_' + family] = 0
            expected['sparse_checked'] -= layers*t*8*512*4
        if compressed and 'gathers' in expected:
            gathers = 5 if family == 'c1' else 3
            expected['gathers'] -= gathers
            expected['reused'] -= layers-gathers
    expected.update(native=native, rejected=failed)


def check_hooks(item, profile, draft='graph', *, probe_shared=False, probe_wkv=False, probe_boundary=None,
                probe_paged=None, probe_dual=None):
    tail = item['hooks'].get('tail910')
    if profile in TAIL_PROFILES:
        require(tail == dict(rope_checked=[5,6], rope_used=[5,6], head_checked=[5,6], head_captured=[5,6]),
                f'Incomplete tail coverage on rank {item["rank"]}: {tail}')
    else:
        require(tail is None, f'Unexpected tail on rank {item["rank"]}')
    paged = item['hooks'].get('paged910')
    if profile in PAGED_PROFILES or probe_paged:
        expected = dict(t5=3, t6=2)
        if profile in PAGED_PROFILES or probe_paged=='prefix':
            expected.update(c1=20, c2=18, checked=PAGED_CHECKS)
        if probe_paged=='legacy-prefix' and profile not in PAGED_PROFILES:
            expected.update(c1=20, c2=18)
        if profile in SPARSE_PROFILES:
            expected.update(sparse_c1=20,sparse_c2=18,sparse_checked=SPARSE_CHECKS)
        if profile in INVERSE_PROFILES:expected.update(inverse=43)
        if profile in REUSE_PROFILES:expected.update(gathers=8,reused=30)
        if profile in PAGED_PROFILES and isinstance(paged, dict) and 'rejected' in paged:
            account_paged_fallback(expected, paged)
        require(paged==expected, f'Incomplete paged attention on rank {item["rank"]}: {paged}')
    else:
        require(paged is None, f'Unexpected paged attention on rank {item["rank"]}')
    if profile in BOUNDARY_PROFILES:
        require(probe_boundary is None, 'Already using both mHC projections')
        probe_boundary='both'
    boundary = item['hooks'].get('boundary910')
    grid = item['hooks'].get('expert_grid')
    require((grid is not None)==(profile in CORE_PROFILES),'Missing or unexpected expert grid')
    if profile in REUSE_PROFILES:
        mode = check_expert_grid(grid,profile in EP_GRIDS,profile in TP_OVERLAP) if grid is not None else 12
        reuse = dict(bias_steps=list(range(5)),c2_rope=[6])
        if profile not in EP_GRIDS:reuse['w1_mode']=mode
        require((boundary or {}).get('piece')==39 and item['hooks'].get('reuse')==reuse,
                f'Incomplete reuse profile on rank {item["rank"]}: {item["hooks"].get("reuse")}')
    else:
        require('piece' not in (boundary or {}) and 'reuse' not in item['hooks'],
                f'Unexpected reuse profile on rank {item["rank"]}')
    dual = (boundary or {}).get('dual')
    if profile in DUAL_PROFILES or probe_dual is not None:
        mode=(6 if profile==TAIL_DQ else 4) if profile in DUAL_PROFILES else probe_dual
        require(dual==dict(mode=mode, routed=40, shared=40)
                and item['hooks'].get('nz8',{}).get('widths')==[320],
                f'Incomplete dual quantization on rank {item["rank"]}: {dual}')
    else:
        require(dual is None, f'Unexpected dual quantization on rank {item["rank"]}')
    if probe_boundary:
        for key,total in [('qa',39),('gate',43)]:
            expected=total if probe_boundary in ('both',key) else 0
            require(boundary and boundary.get(key)==dict(ready=expected,captured=expected),
                    f'Incomplete mHC {key} coverage on rank {item["rank"]}: {boundary}')
    else:
        require(boundary is None, f'Unexpected mHC boundary on rank {item["rank"]}')
    wkv = item['hooks'].get('engram_tp8')
    if profile in WKV_PROFILES or probe_wkv:
        require(wkv and all(wkv.get(k)==2 for k in ('ready','active','captured'))
                and wkv.get('live_checks')==(0 if probe_wkv else 2),
                f'Incomplete Engram TP8 checks on rank {item["rank"]}: {wkv}')
        widths = wkv.get('widths')
        require(isinstance(widths,list) and len(widths)==1 and type(widths[0])==int
                and 3200<=widths[0]<=12800 and widths[0]%128==0,
                f'Invalid Engram shard width on rank {item["rank"]}: {widths}')
    else:
        require(wkv is None, f'Unexpected Engram TP8 split on rank {item["rank"]}')
    share = item['hooks'].get('share8')
    if profile in W8_PROFILES or probe_shared:
        require(share and all(share.get(k)==43 for k in ('ready','active','captured')),
                f'Incomplete TP8 W8A8 shared MLP on rank {item["rank"]}: {share}')
    else:
        require(share is None, f'Unexpected TP8 W8A8 shared MLP on rank {item["rank"]}')
    require((share or {}).get('add')==(43 if profile in ADD_PROFILES else None),
            f'Unexpected shared add on rank {item["rank"]}')
    require((share or {}).get('overlap')==(43 if profile in (*EP_OVERLAP,*TP_OVERLAP) else None),
            f'Unexpected shared overlap on rank {item["rank"]}')
    aux = item['hooks'].get('aux')
    if profile in AUX_PROFILES:
        require(draft == 'graph' and aux and aux.get('ngram') is True
                and aux.get('lookups') == ['qli6','qsli6','smla5','smla6']
                and aux.get('scan_installed') == ['draft','target']
                and aux.get('graph_limits') == [512,1025],
                f'Incomplete auxiliary coverage on rank {item["rank"]}: {aux}')
    else:
        require(aux is None, f'Unexpected auxiliary coverage on rank {item["rank"]}')
    check_stream(item['hooks'], item['rank'], profile, run=True, draft=draft)
    nz = item['hooks'].get('nz8', {})
    if profile in NZ_PROFILES:
        require(all(nz.get(name) == 40 for name in ('validated', 't6', 'captured'))
                and nz.get('widths') in ([288], [320]),
                f'Incomplete T6 NZ coverage on rank {item["rank"]}, layers {nz}')
    else:
        require(not nz, f'Unexpected NZ coverage on rank {item["rank"]}')
    d = item['hooks'].get('nz5', {})
    if profile in NZ_DRAFT:
        require(d.get('validated') == d.get('t5') == 3 and d.get('widths') == nz['widths'] and
                (draft != 'graph' or d.get('captured') == 3),
                f'Incomplete T5 NZ coverage on rank {item["rank"]}, layers {d}')
    else:
        require(not d, f'Unexpected draft NZ coverage on rank {item["rank"]}')
    qb = item['hooks'].get('qb_rope', [])
    if profile.startswith('fast-qb'):
        require(6 in qb, f'Fused query RoPE inactive on rank {item["rank"]}, seen {qb}')
        require(6 in item['hooks'].get('qb_capture', []),
                f'Fused Q_B missing from T6 graph capture on rank {item["rank"]}')
    else:
        require(not qb, f'Unexpected fused query on rank {item["rank"]}')
    check_wo(item, profile, draft)
    for name in ('mhc', 'qkv910', 'kv910', 'slot910'):
        if name=='mhc' and probe_boundary=='both':
            # Both shifted boundaries are checked above, including the T5 draft.
            continue
        seen = item['hooks'][name]
        if profile.startswith('fast'):
            expected = (6,) if name in ('qkv910', 'mhc') else (5, 6)
            require(any(t in seen for t in expected), f'{name} inactive on rank {item["rank"]}, seen {seen}')
        else:
            require(not seen, f'{name} unexpectedly active on native')


def check_limit(row):
    upper = row.get('upper')
    require(type(upper) is int and upper >= 6, f'Missing BS1 length bound: {upper}')
    expected = 512 if upper <= 512 else 1025 if upper <= 1025 else 0
    require(row.get('graph_limit') == expected,
            f'Wrong graph for prefix bound {upper}: {row.get("graph_limit")}')


def t6_intervals(shape):
    return [i for i in range(len(shape)-1) if shape[i]==shape[i+1]==(6,5,0)]


def decode_edges(record):
    """Separate omitted T6 intervals from the difference between two timing windows."""
    rows=ranks(record['details'])[0]['rows']
    ids=t6_intervals([(r['t'],r['k'],r['new']) for r in rows])
    require(len(ids)>6,'Too few T6 steps for an edge audit')
    elapsed=[(b['ns']-a['ns'])/1e6 for a,b in zip(rows,rows[1:])]
    require(all(math.isfinite(x) and x>=0 for x in elapsed),'Invalid edge timestamps')
    t6=[elapsed[i] for i in ids]
    # Driver first-to-last token and worker execute_model intervals have different
    # endpoints. Their signed difference cannot be attributed to any one kernel.
    return dict(first3_ms=t6[:3],last3_ms=t6[-3:],
                before_first_pair_ms=sum(elapsed[:ids[0]]),
                after_last_pair_ms=sum(elapsed[ids[-1]+1:]),
                unpaired_inside_ms=sum(elapsed[ids[0]:ids[-1]+1])-sum(t6),
                token_minus_t6_ms=1000*record['decode_s']-sum(t6))


def measure(record, profile, draft, *, physical=8):
    """Return aligned intervals per rank. Final asynchronous flush may skip draft."""
    require(0 < record['decode_s'] <= record['elapsed_s'] and record['ttft_ms'] >= 0,
            'Invalid request timestamps')
    c = record['counters']
    require(c.get(DRAFTS, 0) > 0 and c.get(PROPOSED) == 5 * c[DRAFTS] and
            0 <= c.get(ACCEPTED, -1) <= c[PROPOSED], 'Missing or invalid DSpark K=5 counters')
    spans = []
    ref = None
    for item in ranks(record['details'], physical=physical):
        # Partial worlds cannot exchange the full eight WKV checks.
        check_hooks(item, profile, draft, probe_wkv=physical<8 and profile in WKV_PROFILES)
        if profile in WKV_PROFILES:
            require(item['hooks']['engram_tp8']['widths']==record['details'][0]['hooks'].get('engram_tp8',{}).get('widths'),
                    f'Engram shard widths disagree on rank {item["rank"]}')
        rows = item['rows']
        shape = [(r['t'], r['k'], r['new']) for r in rows]
        if ref is None:
            ref = shape
        require(shape == ref, f'Ranks disagree on scheduled tokens at rank {item["rank"]}')
        intervals = t6_intervals(shape)
        require(len(intervals) > 6, 'Too few consecutive T=6 K=5 steps. Increase --tokens.')
        for i in intervals:
            r = rows[i]
            if profile in AUX_PROFILES:
                check_limit(r)
            require(r.get('target_graph') == 6 and
                    r.get('draft_graph') == (5 if draft == 'graph' else None),
                    f'Unexpected graph replay rank {item["rank"]} step {i}: {r}')
        ms = [(rows[i+1]['ns'] - rows[i]['ns']) / 1e6 for i in intervals[3:-3]]
        require(min(ms) > 0, 'Non-monotonic execute_model times')
        spans.append(ms)
    return spans


def rank_memory(records):
    """Keep device samples separate from peak framework allocations."""
    by_rank={}
    for record in records:
        for d in record['details']:
            by_rank.setdefault(d['rank'],[]).append(d)
    rows=[]
    for rank,samples in sorted(by_rank.items()):
        item=dict(rank=rank,peak_allocated_gib=max(x['peak'] for x in samples)/2**30)
        for key,field,reduce in (('peak_reserved','peak_reserved_gib',max),
                                 ('allocated','max_sampled_allocated_gib',max),
                                 ('reserved','max_sampled_reserved_gib',max),
                                 ('total','device_total_gib',min),
                                 ('free','min_sampled_device_free_gib',min)):
            values=[x.get('memory',{}).get(key) for x in samples]
            if all(type(v) is int and v>=0 for v in values):
                item[field]=reduce(values)/2**30
        rows.append(item)
    return rows


def summarize(records, profile, draft, *, audit=False):
    per_rank = [[] for _ in range(8)]
    requests = []
    for x in records:
        spans = measure(x, profile, draft)
        if audit:
            step = mean(spans[0])
            c = x['counters']
            requests.append(dict(seed=x['seed'], samples=len(spans[0]), mean_ms=step,
                                 edges=decode_edges(x),
                                 p95_ms=sorted(spans[0])[math.ceil(.95 * len(spans[0])) - 1],
                                 drafts=c[DRAFTS], accepted=c[ACCEPTED],
                                 mean_tokens_per_step=1 + c[ACCEPTED] / c[DRAFTS],
                                 decode_tps=(x['tokens']-1) / x['decode_s'],
                                 normalized_tps=4661 / step))
        for dest, times in zip(per_rank, spans):
            dest.extend(times)
    ms = sorted(per_rank[0])
    per_rank_mean = list(map(mean, per_rank))
    drafts = sum(x['counters'][DRAFTS] for x in records)
    accepted = sum(x['counters'][ACCEPTED] for x in records)
    tokens = sum(x['tokens'] for x in records)
    result = dict(samples=len(ms), mean_ms=mean(ms), p50_ms=median(ms), p95_ms=ms[math.ceil(.95 * len(ms)) - 1],
                  rank_means_ms=per_rank_mean, slow_rank=per_rank_mean.index(max(per_rank_mean)),
                  memory_by_rank=rank_memory(records),
                  peak_gib=max(d['peak'] for x in records for d in x['details']) / (2**30),
                  accepted=accepted, drafts=drafts, mean_tokens_per_step=1 + accepted / drafts,
                  ttft_ms=mean(x['ttft_ms'] for x in records),
                  decode_tps=(tokens - len(records)) / sum(x['decode_s'] for x in records),
                  e2e_tps=tokens / sum(x['elapsed_s'] for x in records),
                  normalized_tps=4661 / mean(ms))
    if audit:
        edges=[r['edges'] for r in requests]
        result['edge_mean']={k:[round(mean(t),3) for t in zip(*(r[k] for r in edges))]
                             for k in ('first3_ms','last3_ms')}
        for k in ('before_first_pair_ms','after_last_pair_ms','unpaired_inside_ms','token_minus_t6_ms'):
            result['edge_mean'][k]=round(mean(r[k] for r in edges),3)
        result.update(requests=requests, acceptance_rate=accepted / (5 * drafts),
                      timing_factor=result['decode_tps'] * result['mean_ms'] /
                                    (1000 * result['mean_tokens_per_step']))
    return result


def factors(a, b):
    """Ratios multiply. The final ratio includes differing timing windows and end effects."""
    return dict(step_factor=a['mean_ms'] / b['mean_ms'],
                length_factor=b['mean_tokens_per_step'] / a['mean_tokens_per_step'],
                timing_factor=b['timing_factor'] / a['timing_factor'])


def audit_pair(a, b, same_output):
    rows = []
    require(len(a['requests']) == len(b['requests']) == len(same_output), 'Missing paired seed')
    for x, y in zip(a['requests'], b['requests']):
        require(x['seed'] == y['seed'], 'Mismatched paired seed')
        rows.append(dict(seed=x['seed'], output_match=same_output[x['seed']],
                         saved_ms=x['mean_ms'] - y['mean_ms'],
                         tokens_per_step_change=y['mean_tokens_per_step'] - x['mean_tokens_per_step'],
                         decode_gain_pct=100 * (y['decode_tps'] / x['decode_tps'] - 1)))
    f = factors(a, b)
    return dict(normalized_gain_pct=100 * (f['step_factor'] - 1),
                saved_ms=a['mean_ms'] - b['mean_ms'], p95_saved_ms=a['p95_ms'] - b['p95_ms'],
                decode_factors=f, per_seed=rows,
                step_wins=sum(x['saved_ms'] > 0 for x in rows), output_matches=sum(same_output.values()))


def validate_options(opt, profile, plan):
    spec = opt['speculative_config']
    load='dummy' if plan.get('weights')=='dummy' else 'safetensors'
    require(opt['model'] == '/weights' and opt['load_format'] == load
            and opt['quantization'] == 'ascend' and opt['tensor_parallel_size'] == 8
            and opt['max_num_seqs'] == 1 and opt['enable_expert_parallel'] == profile.endswith('-ep')
            and opt['engram_config']['cpu_offload'] is True and not opt['enable_prefix_caching']
            and opt['gpu_memory_utilization'] == plan['memory'] and opt['max_model_len'] == plan['context']
            and spec == dict(method='dspark', num_speculative_tokens=5, draft_sample_method='probabilistic',
                             enforce_eager=plan['draft'] == 'eager'),
            f'{profile} differs from {plan.get("weights","real")} TP8 DSpark plan')


def report(root, requested=None, *, audit=False):
    plan = json.loads((root / 'plan.json').read_text())
    weights=plan.get('weights','real')
    ck=plan['checkpoint']
    require(weights in ('real','dummy') and ck.get('weights','real')==weights,
            'Checkpoint and planned weights differ')
    if weights=='dummy':
        require(not plan.get('evaluation') and not plan.get('trust_remote_code') and
                ck.get('engram_buckets')==DUMMY_BUCKETS and ck.get('engram_rows')==DUMMY_ROWS and
                ck.get('shards')==0 and ck.get('bytes')==0, 'Invalid dummy benchmark settings')
        print('DUMMY performance screen only. No accuracy or validated speedup.')
    check = json.loads((root / 'check/done.json').read_text())
    require(check['hccl'] == 'passed' and len(check['chips']) == 8 and check['soc'] == plan['soc']
            and check['checkpoint'] == plan['checkpoint'], 'Incomplete device or checkpoint preflight')
    out = dict(soc=plan['soc'], base_image=plan['base_image'], image_id=plan['image_id'],
               versions=check['versions'], tp8_w2_k=check.get('tp8_w2_k'), profiles={}, comparisons={})
    if audit:
        # The audit is meant for local sharing. Do not include paths or hashes.
        out = dict(soc=plan['soc'], draft=plan['draft'], tokens=plan['tokens'],
                   temperature=plan['temperature'], tp8_w2_k=check.get('tp8_w2_k'),
                   profiles={}, comparisons={})
    out['weights']=weights
    if weights=='dummy':
        out.update(performance_only=True,engram_buckets=DUMMY_BUCKETS)
    sum_method=plan.get('sum_method','native')
    require(sum_method in ('native','gather','fp32') and check.get('sum_method','native')==sum_method
            and (sum_method=='native' or plan['draft']=='graph'), 'Hidden sum preflight mismatch')
    out['sum_method']=sum_method
    mode=plan.get('hccl_mode','inherit')
    env=check.get('hccl_env')
    require(check.get('hccl_mode','inherit')==mode and mode in ('inherit','aiv','default','deterministic'),
            'Missing HCCL mode in preflight')
    if mode=='deterministic':
        require(isinstance(env,dict) and env.get('HCCL_DETERMINISTIC')=='true',
                'Deterministic HCCL request missing in preflight')
        if (plan.get('ep_prefetch') or {}).get('requested_expansion')=='AIV':
            require(env.get('HCCL_OP_EXPANSION_MODE')=='AIV','AIV missing in preflight')
    elif mode!='inherit':
        require(isinstance(env,dict) and env.get('HCCL_OP_EXPANSION_MODE')==('AIV' if mode=='aiv' else None),
                'HCCL mode mismatch in preflight')
    if env is not None:
        out.update(hccl_mode=mode,hccl_env=env)
    diagnosed = plan.get('diagnose', False)
    repeated = {}
    if diagnosed:
        from diagnostics import assess
        out['diagnostics'] = {}
    canaries = {}
    warmups = {}
    outputs = {}
    prompts = {}
    profiles = plan['profiles'] if requested is None else requested
    require(bool(profiles) and len(profiles) == len(set(profiles))
            and set(profiles) <= set(plan['profiles']) <= set(PROFILES),
            'Choose valid, distinct profiles from the saved plan')
    name = 'audit' if audit else 'summary'
    dest = root / (name + ('' if requested is None else '-' + '-'.join(profiles)) + '.json')
    expected = [(n, plan['seed'] + i) for n in plan['lengths'] for i in range(plan['repeat'])]
    for profile in profiles:
        p = root / profile
        done = json.loads((p / 'done.json').read_text())
        if 'loaded_s' in done:
            loaded=done['loaded_s']
            require(type(loaded) in (int,float) and math.isfinite(loaded) and loaded>0,
                    f'{profile} invalid engine load duration')
            out.setdefault('loaded_s',{})[profile]=loaded
        require(done.get('sum_method','native')==sum_method and
                ('reduce910' in done.get('patches','').split(','))==(sum_method!='native'),
                f'{profile} hidden sum differs from preflight')
        require(done.get('hccl_mode','inherit')==mode and done.get('hccl_env')==env,
                f'{profile} HCCL settings differ from preflight')
        require(done['profile'] == profile and done['soc'] == plan['soc'] and
                done['versions'] == check['versions'] and done['checkpoint'] == plan['checkpoint'],
                f'{profile} does not match preflight')
        if profile.startswith('fast-qb'):
            require(done.get('qb_mode') == 9, 'Unexpected or missing Q_B mode')
        require(done.get('wo8', False) is profile.startswith('fast-qb-wo'), 'Unexpected Wo_A/Wo_B configuration')
        require(done.get('nz8', False) is (profile in NZ_PROFILES), 'Unexpected NZ expert configuration')
        require(done.get('nz5', False) is (profile in NZ_DRAFT), 'Unexpected NZ draft configuration')
        require(done.get('aux', False) is (profile in AUX_PROFILES), 'Unexpected auxiliary configuration')
        require(done.get('paged', False) is (profile in PAGED_PROFILES), 'Unexpected paged attention')
        require(done.get('shared_add', False) is (profile in ADD_PROFILES), 'Unexpected shared add')
        require(done.get('tp_overlap',False) is (profile in TP_OVERLAP), 'Unexpected TP8 shared overlap')
        require(done.get('ep_overlap',False) is (profile in EP_OVERLAP), 'Unexpected shared overlap')
        require(done.get('tail',False) is (profile in TAIL_PROFILES), 'Unexpected tail selection')
        require(done.get('reuse', False) is (profile in REUSE_PROFILES), 'Unexpected reuse selection')
        request = plan.get('kernel_cores','auto') if profile in CORE_PROFILES else None
        require(done.get('kernel_cores') == request, 'Unexpected expert grid request')
        require(done.get('inverse', False) is (profile in INVERSE_PROFILES), 'Unexpected inverse RoPE')
        require(done.get('sparse', False) is (profile in SPARSE_PROFILES), 'Unexpected sparse attention')
        require(done.get('dual') == (('6' if profile==TAIL_DQ else '4') if profile in DUAL_PROFILES else None), 'Unexpected dual quantization')
        require(done.get('share8') == ('1,1' if profile in W8_PROFILES else None),
                'Unexpected shared W8A8 configuration')
        require(done.get('wkv') == ('nd' if profile in WKV_PROFILES else None),
                'Unexpected Engram TP8 configuration')
        require(done.get('boundary') == ('both' if profile in BOUNDARY_PROFILES else None),
                'Unexpected mHC projection configuration')
        require(done.get('stream_ep', False) is (profile in STREAM_PROFILES),
                'Unexpected streaming EP8 expert configuration')
        require(done.get('record_routes',False) is plan.get('record_routes',False),
                f'{profile} route sample plan mismatch')
        if plan.get('record_routes'):
            from route_data import inspect_samples
            _,stats=inspect_samples(p/'routes.json',profile,plan['lengths'])
            out.setdefault('route_load',{})[profile]=stats
        require(done.get('rank_trace',False) is plan.get('rank_trace',False) and
                (not plan.get('rank_trace') or plan.get('operators')),f'{profile} rank trace plan mismatch')
        require(done.get('diagnose', False) is diagnosed, f'{profile} diagnostic plan mismatch')
        require(done.get('evaluation') == plan.get('evaluation'), f'{profile} evaluation inputs differ')
        if plan.get('evaluation'):
            with (p/'eval-output.jsonl').open() as rows:
                count=0
                for count,line in enumerate(rows,1):
                    item=json.loads(line)
                    require(item['index']==count-1 and 0<len(item['token_ids'])<=512 and
                            all(type(t) is int and 0<=t<129280 for t in item['token_ids']),
                            f'{profile} invalid evaluation output')
                require(count==plan['evaluation']['count'], f'{profile} incomplete evaluation')
            out['evaluation_count']=count
        validate_options(done['options'], profile, plan)
        w2_k = 2304 if profile.endswith('-ep') else check.get('tp8_w2_k', 288)
        if 'tp8_w2_k' in check:
            require(w2_k is not None and done.get('w2_k') == w2_k, f'{profile} W2 differs from preflight')
        require(('placement910' in done.get('patches','').split(','))==('engram_nodes' in plan),
                'Engram allocation patch differs from plan')
        inspection=json.loads((p / 'inspection.json').read_text())
        if plan.get('a3_ep_allgather'):
            require(plan['soc']=='a3' and plan['weights']=='dummy' and profile==TAIL_EP
                    and mode=='deterministic' and sum_method=='native'
                    and all(item.get('moe_policy')=='ALLGATHER' for item in ranks(inspection)),
                    'Missing or incompatible A3 AllGather policy')
            out['a3_ep_allgather']=True
        else:
            require(all('moe_policy' not in item for item in inspection),'Undeclared MoE policy probe')
        check_inspection(inspection, profile, plan['soc'], w2_k, env, sum_method,plan.get('engram_nodes'))
        warm = json.loads((p / 'canary.json').read_text())
        require(warm['temperature'] == 0 and warm['tokens'] == 64 and warm['seed'] == plan['seed'],
                f'{profile} missing greedy warmup')
        canaries[profile] = (warm['prompt_sha256'], warm['output_sha256'])
        warmups[profile] = warm
        require(all(canaries[profile]), f'{profile} missing canary digest')
        records = [json.loads(line) for line in (p / 'requests.jsonl').read_text().splitlines()]
        require([(x['prompt'], x['seed']) for x in records] == expected, f'{profile} incomplete requests')
        bitmap = (plan.get('ep_prefetch') or {}).get('bitmap')
        if bitmap:
            require(plan.get('a3_ep_allgather'), 'Bitmap requires A3 AllGather')
            for row in [warm, *records]:
                check_bitmap(row, bitmap)
            out['ep_bitmap'] = bitmap
        elif any('bitmap910' in r.get('hooks', {}) for r in warm['details']):
            raise ValueError('Undeclared bitmap worker')
        fast8 = (plan.get('ep_prefetch') or {}).get('fast8')
        if fast8:
            require(bitmap=='on', 'fast8 needs active bitmap')
            for row in [warm, *records]:
                check_fast8(row, fast8, plan['ep_prefetch'].get('fast8_schedule','base'))
            out['ep_fast8_schedule'] = plan['ep_prefetch'].get('fast8_schedule','base')
            out['ep_fast8'] = fast8
        elif any('peer8' in r.get('hooks', {}) for r in warm['details']):
            raise ValueError('Undeclared fast8 worker')
        if profile in CORE_PROFILES:
            def grids(record):
                return [r['hooks'].get('expert_grid', {}) for r in ranks(record['details'])]
            all_grids = grids(records[0])
            require(all(g.get('request')==request for g in all_grids)
                    and all(grids(r)==all_grids for r in records), 'Inconsistent expert grid')
            out.setdefault('expert_grids', {})[profile] = all_grids
            print(f'{profile} W1/W2 grid by rank', [g.get('grid') for g in all_grids])
        if profile in PAGED_PROFILES:
            def paged_paths(record):
                return [r['hooks'].get('paged910', {}) for r in ranks(record['details'])]
            coverage = paged_paths(records[0])
            require(all(paged_paths(r) == coverage for r in records),
                    f'Inconsistent paged attention paths in {profile}')
            native_layers = [row.get('native', {}) for row in coverage]
            out.setdefault('paged_paths', {})[profile] = coverage
            out.setdefault('paged_native_fallback', {})[profile] = any(native_layers)
            print(f'{profile} paged attention native layers by rank', native_layers)
        if profile.startswith('fast-qb-wo'):
            def variants(record):
                return [r['hooks'].get('wo8_layers',{}).get('paths') for r in ranks(record['details'])]
            paths = variants(records[0])
            if any(v is not None for v in paths):
                require(all(v is not None for v in paths) and all(variants(r)==paths for r in records),
                        f'Inconsistent Wo paths in {profile}')
                fallback = any('native' in counts for rank in paths for counts in rank.values())
                out.setdefault('wo_paths', {})[profile] = paths
                out.setdefault('wo_native_fallback', {})[profile] = fallback
                print(f'{profile} Wo native fallback={fallback}, rank 0 {paths[0]}')
        for x in records:
            if profile in NZ_PROFILES:
                require(all(d['hooks'].get('nz8', {}).get('widths') == [w2_k] for d in x['details']),
                        f'{profile} NZ hook layout differs from preflight')
            require(x['tokens'] == plan['tokens'] and x['temperature'] == plan['temperature']
                    and prompts.setdefault(x['prompt'], x['prompt_sha256']) == x['prompt_sha256'],
                    f'{profile} mismatched sampling or prompt')
        if diagnosed:
            diagnostic = json.loads((p / 'diagnostics.json').read_text())
            hashes, status = assess(diagnostic, warm, plan, prompts,
                                    lambda req:measure(req, profile, plan['draft']))
            repeated[profile] = hashes
            out['diagnostics'][profile] = status
            for length, timing in status['event_times'].items():
                row = timing['ranks'][0]
                print(f'{profile} L={length} post-run NPU rank 0, {timing["samples"]} cycles',
                      {k:round(v,4) for k,v in row.items() if k.endswith('_ms')})
        outputs[profile] = {(x['prompt'], x['seed']): x['output_sha256'] for x in records}
        require(all(outputs[profile].values()), f'{profile} missing output digest')
        out['profiles'][profile] = {}
        for n in plan['lengths']:
            group = [x for x in records if x['prompt'] == n]
            stats = summarize(group, profile, plan['draft'], audit=audit)
            out['profiles'][profile][n] = stats
            print(f"{profile} L={n} mean={stats['mean_ms']:.3f} ms p50={stats['p50_ms']:.3f} "
                  f"p95={stats['p95_ms']:.3f} decode={stats['decode_tps']:.2f} tok/s "
                  f"accept_length={stats['mean_tokens_per_step']:.3f} "
                  f"normalized@4.661={stats['normalized_tps']:.2f} tok/s")
            if audit:
                for row in stats['requests']:
                    print(f"  seed={row['seed']} step={row['mean_ms']:.3f} ms "
                          f"tokens/step={row['mean_tokens_per_step']:.3f} decode={row['decode_tps']:.2f}")
    unstable = {k for k, status in out.get('diagnostics',{}).items() if status['unstable_lengths']}
    failed = [k+'_unstable' for k in sorted(unstable)]
    pairs = [(base + suffix, candidate + suffix)
             for suffix in ('', '-ep')
             for base, candidate in (('native', 'fast'), ('native', 'fast-qb'), ('fast', 'fast-qb'),
                                     ('native', 'fast-qb-wo'), ('fast-qb', 'fast-qb-wo'))]
    pairs += [('native', 'nz'), ('native', 'fast-qb-wo-nz'), ('fast-qb-wo', 'fast-qb-wo-nz'),
              ('nz', 'fast-qb-wo-nz'), ('native', 'nz-draft'), ('nz', 'nz-draft'),
              ('native', 'fast-qb-wo-nz-draft'), ('fast-qb-wo-nz', 'fast-qb-wo-nz-draft'),
              ('nz-draft', 'fast-qb-wo-nz-draft'), ('fast-qb-wo', 'fast-qb-wo-nz-draft')]
    pairs += [('native-ep', candidate) for candidate in STREAM_PROFILES]
    pairs += [('native', AUX_TP), ('fast-qb-wo-nz-draft', AUX_TP), ('fast-qb-wo-stream-ep', AUX_EP)]
    pairs += [('native', W8_TP), (AUX_TP, W8_TP), (AUX_EP, W8_EP)]
    pairs += [('native', WKV_TP), (W8_TP, WKV_TP), (W8_EP, WKV_EP),
              (AUX_TP, WKV_TP), (AUX_EP, WKV_EP)]
    pairs += [('native', FUSED_TP), ('native', FUSED_WKV_TP)]
    pairs += [('native', TAIL_DQ), ('fast-qb', TAIL_DQ), (CORE_DQ, TAIL_DQ), (OVERLAP_DQ, TAIL_DQ),
              ('fast-qb-ep', TAIL_EP), (CORE_EP, TAIL_EP), (OVERLAP_EP, TAIL_EP)]
    pairs += [(ADD_DQ, OVERLAP_DQ), (ADD_DQ, TAIL_DQ), (ADD_EP, TAIL_EP)]
    pairs += [('native', OVERLAP_DQ), ('fast-qb', OVERLAP_DQ), (CORE_DQ, OVERLAP_DQ),
              ('fast-qb-ep', OVERLAP_EP), (CORE_EP, OVERLAP_EP), (ADD_EP, OVERLAP_EP),
              ('fast-qb-ep', CORE_EP), (ADD_EP, CORE_EP),
              ('native', CORE_DQ), ('fast-qb', CORE_DQ), (ADD_DQ, CORE_DQ), (REUSE_DQ, CORE_DQ),
              ('native', REUSE_DQ), ('fast-qb', REUSE_DQ), (ADD_DQ, REUSE_DQ),
              ('native', ADD_TP), ('native', ADD_DQ), (ADD_TP, ADD_DQ),
              (INVERSE_TP, ADD_TP), (INVERSE_EP, ADD_EP), (INVERSE_DQ, ADD_DQ),
              ('fast-qb', ADD_TP), ('fast-qb', ADD_DQ), ('fast-qb-ep', ADD_EP)]
    pairs += [('native', INVERSE_TP), ('native', INVERSE_DQ), (INVERSE_TP, INVERSE_DQ),
              (SPARSE_TP, INVERSE_TP), (SPARSE_EP, INVERSE_EP), (SPARSE_DQ, INVERSE_DQ),
              ('fast-qb', INVERSE_TP), ('fast-qb', INVERSE_DQ), ('fast-qb-ep', INVERSE_EP)]
    pairs += [('native', SPARSE_TP), ('native', SPARSE_DQ), (SPARSE_TP, SPARSE_DQ),
              (PAGED_TP, SPARSE_TP), (PAGED_EP, SPARSE_EP), (DUAL_TP, SPARSE_DQ),
              ('fast-qb', SPARSE_TP), ('fast-qb', SPARSE_DQ), ('fast-qb-ep', SPARSE_EP)]
    pairs += [('native', PAGED_TP), ('native', DUAL_TP), (PAGED_TP, DUAL_TP),
              (FUSED_WKV_TP, PAGED_TP), (FUSED_WKV_TP, DUAL_TP), (FUSED_WKV_EP, PAGED_EP),
              ('fast-qb', PAGED_TP), ('fast-qb', DUAL_TP), ('fast-qb-ep', PAGED_EP)]
    for base, w8, wkv, fused, full in [('fast-qb', W8_TP, WKV_TP, FUSED_TP, FUSED_WKV_TP),
                                      ('fast-qb-ep', W8_EP, WKV_EP, FUSED_EP, FUSED_WKV_EP)]:
        pairs += [(w8, fused), (wkv, full), (fused, full), (base, full), (base, fused)]
    pairs += [('fast-qb-ep', 'fast-qb-stream-ep'), ('fast-qb-wo-ep', 'fast-qb-wo-stream-ep'),
              ('fast-qb-stream-ep', 'fast-qb-wo-stream-ep'), ('stream-ep', 'fast-qb-stream-ep')]
    for native, fast in pairs:
        key = fast if native.startswith('native') else fast + '_vs_' + native
        if fast not in canaries:
            continue
        if native not in canaries:
            if not native.startswith('native'):
                continue
            out['comparisons'][key] = dict(greedy_match=None)
            print(f'{fast} has no matching baseline. No A/B speedup calculated.')
            continue
        ok = canaries[native] == canaries[fast]
        comp = out['comparisons'][key] = dict(greedy_match=ok)
        if any(out.get('wo_native_fallback', {}).get(k) for k in (fast, native)):
            comp['wo_native_fallback'] = True
            print(f'{key} includes native Wo fallback. Compare the complete profiles only.')
        if any(out.get('paged_native_fallback', {}).get(k) for k in (fast, native)):
            comp['paged_native_fallback'] = True
            print(f'{key} includes native paged attention fallback. Compare the complete profiles only.')
        if not ok:
            from diagnostics import first_difference
            i=first_difference(warmups[native],warmups[fast])
            if i:
                comp['first_different_token']=i
                print(f'{key} greedy outputs first differ at token {i} (1-based)')
        anchor = 'native-ep' if fast.endswith('-ep') else 'native'
        if not ok or (anchor in canaries and canaries[anchor] != canaries[fast]):
            if ok:
                comp['native_greedy_match'] = False
            failed.append(key)
            print(f'SKIP {key} due to greedy canary mismatch')
            continue
        if diagnosed:
            sources = {native,fast}
            if anchor in repeated:
                sources.add(anchor)
            different = [n for n in repeated[fast] if len({repeated[k][n] for k in sources}) > 1]
            comp['greedy_replay_match'] = not different and not (sources & unstable)
            if not comp['greedy_replay_match']:
                comp['different_lengths'] = different
                comp['unstable_profiles'] = sorted(sources & unstable)
                failed.append(key)
                print(f'SKIP {key} due to a repeated greedy mismatch')
                continue
        if plan['temperature'] == 0 and (outputs[fast] != outputs[native] or
                                         (anchor in outputs and outputs[fast] != outputs[anchor])):
            comp['greedy_requests_match'] = False
            failed.append(key)
            print(f'SKIP {key} due to a greedy measured-output mismatch')
            continue
        if weights=='dummy':
            print(f'{key} dummy observation only')
            continue
        if plan.get('suite') == 'first-ep' and not diagnosed:
            comp['greedy_replay_match'] = None
            print(f'{key} observation only. Greedy replay has not been measured.')
            continue
        for n in plan['lengths']:
            a, b = (out['profiles'][k][n] for k in (native, fast))
            comp[n] = dict(step_reduction_pct=100 * (1 - b['mean_ms'] / a['mean_ms']),
                           decode_gain_pct=100 * (b['decode_tps'] / a['decode_tps'] - 1))
            print(f"{fast} vs {native} L={n} step reduction={comp[n]['step_reduction_pct']:.2f}% "
                  f"decode gain={comp[n]['decode_gain_pct']:.2f}%")
            if audit:
                same = {i: outputs[native][n, i] == outputs[fast][n, i] for length, i in expected if length == n}
                comp[n].update(audit_pair(a, b, same))
                f = comp[n]['decode_factors']
                print(f"  step x{f['step_factor']:.5f} * tokens/step x{f['length_factor']:.5f} "
                      f"* timing x{f['timing_factor']:.5f}, identical outputs {sum(same.values())}/{len(same)}")
    if audit or weights=='dummy':
        out['failed_comparisons'] = failed
    save(dest, out)
    if plan.get('operators'):
        from operators import feedback
        dst=dest.with_suffix('.operators.md')
        dst.write_text(feedback(root,plan,profiles), encoding='utf-8')
        print('Optional kernel detail', dst)
    print('Audit' if audit else 'Summary', dest)
    require(not failed, f'Greedy canary mismatch, replay mismatch or measured greedy mismatch: {failed}. Do not use these as validated speedups.')
    return out


if __name__ == '__main__':
    # This single file can also run against the 0.35 board.py and weights.py in older trees.
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Audit saved bench8 results without Docker or an NPU')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profiles', help='Only the listed completed profiles (comma-separated)')
    args = parser.parse_args()
    report(args.output, args.profiles.split(',') if args.profiles else None, audit=True)
