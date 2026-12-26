"""Recompute route statistics, expert storage, and measured read throughput on CPU."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics as st

import numpy as np

from geometry import (
    CASES, ORDER, CHUNK, H, SPECS, counts, load, pack, plans, pool_size, shape, tables,
)

ROOT = Path(__file__).resolve().parent
ROUTES = ROOT.parent / 'w4a8/routes.npz'
DIGEST = 'd92445c400db5b32e0ef166039465a1b202cd86f45af4742e1eb41cf4b911c51'


def matrices():
    """Illustrative single-read ledger of selected non-routed weights, bytes per rank."""
    return dict(wo=43*(4096+H)*1024*2, qa_kv_qb=43*(H*1792+1280*4096),
                shared=43*H*(576+288), gate=(40*384+3*128)*H*2,
                mhc=43*2*24*20480*4, heads=2*16160*H*2)


def footprint(ep):
    experts = sum(layers*e//ep for _, layers, e, _ in SPECS)
    width = 2304*ep//8
    w4 = experts * (2*width + math.ceil(width/64)*64)*H//2
    assert w4 == pool_size(ep)*CHUNK
    channels = experts * (2*width + H)
    return w4, channels*12


def read(path, n):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert rows and len({r['seed'] for r in rows}) == 1
    for r in rows:
        assert r['device'] == 'Ascend910_9382' and r['blocks'] == 48
        assert len(r['ms']) == n and all(math.isfinite(t) and t > 0 for t in r['ms'])
        assert r['median_ms'] == st.median(r['ms'])
    return rows


def contiguous(path):
    rows = read(path, 96)
    assert len(rows) == 6
    assert {(r['tile'], r['bypass']) for r in rows} == {
        (tile, bypass) for tile in (16384, 32768, 65536) for bypass in (False, True)}
    for r in rows:
        assert r['bytes'] == 86400*65536
        assert r['checked'] == r['blocks']*r['tile']//2
        assert r['read_tb_s'] == r['bytes']/r['median_ms']/1e9
    return next(r['read_tb_s'] for r in rows if r['tile']==65536 and r['bypass'])


def totals(length, ep, policy):
    src = load(ROUTES, length)
    selected = tables(src, ep, policy)
    # Independent scalar-count control via a per-expert hit bitmap.
    total = np.zeros(256, np.int64)
    for x, group, (_, layers, e, slots) in zip(src, selected, SPECS):
        n = np.zeros((256*layers, e), bool)
        n[np.arange(len(n))[:, None], x.reshape(-1, slots)] = True
        logical = n.reshape(256, layers, ep, e//ep).sum(-1)
        if policy in ('slots','sorted'):
            expected = np.full((256,layers),slots)
        elif policy == 'fixed0':
            expected = logical[:,:,0]
        else:
            expected = logical.max(-1)
        assert np.array_equal(counts(group), expected)
        total += expected.sum(axis=1) * sum(shape(ep))
    for i in (0, 51, 255):
        pieces = plans(selected,ep,i)
        assert len(pieces) == 86
        assert sum(len(x) for x in pieces)*CHUNK == total[i]
        for blocks in (40, 48):
            rows = pack(pieces,blocks)
            for row,idx in zip(rows,pieces):
                lens = row[:,0]
                assert 0 <= lens.min() <= lens.max() < row.shape[1]
                assert lens.sum() == len(idx)
                assert idx.size == 0 or (idx.min()>=0 and idx.max()<pool_size(ep))
                assert np.array_equal(row[:,1:].T.ravel()[:idx.size], idx)
    return total


def route_rows(path, cases, volume, n):
    records = read(path,n)
    assert len(records)==2*len(cases)
    result = {}
    for r in records:
        ix = r['route_ids']
        assert ix == random.Random(r['seed']).sample(range(256),n)
        key = (r['length'],r['ep'],r['policy'])
        assert key not in result and key in volume
        assert r['tile']==CHUNK and r['units']==pool_size(1)
        assert r['checked']==86*r['blocks']*32*n
        assert np.array_equal(volume[key][ix],r['bytes'])
        assert r['mean_ms']==st.mean(r['ms'])
        assert math.isclose(r['read_tb_s'],sum(r['bytes'])/sum(r['ms'])/1e9)
        result[key]=r
    assert set(result)=={(l,e,p) for l in (128,2048) for e,p in cases}
    return result


def main(bw):
    assert sha256(ROUTES.read_bytes()).hexdigest()==DIGEST
    print('EP groups | expert TP | logical K | W4 GiB | scale+bias GiB | total GiB')
    for ep in (1,2,4,8):
        w4,aux = footprint(ep)
        print(ep,8//ep,2304*ep//8,*(round(x/2**30,5) for x in (w4,aux,w4+aux)))
    print('Selected non-routed matrices, GB',round(sum(matrices().values())/1e9,6))
    rates=[contiguous(ROOT/f'a3_stream{i}.jsonl') for i in (0,1)]
    print('64 KiB continuous, L2 bypass, median TB/s',*(round(x,5) for x in rates))
    speed=st.mean(rates) if bw is None else bw
    if not math.isfinite(speed) or speed<=0:
        raise ValueError('Pass a positive finite TB/s value')
    print('Illustrative matrix-only times at',round(speed,5),'TB/s')
    volume={(l,e,p):totals(l,e,p) for l in (128,2048) for e,p in set(CASES+ORDER)}
    for name,cases,n in [('routed',CASES,256),('order',ORDER,128)]:
        rows=[route_rows(ROOT/f'a3_{name}{i}.jsonl',cases,volume,n) for i in (0,1)]
        print(name,'| length EP policy | all-256 GB | estimate incl. dense ms | routed reads measured ms, mean TB/s')
        for length in (128,2048):
            for e,p in cases:
                key=(length,e,p)
                v=volume[key].mean()
                estimate=(v+sum(matrices().values()))/speed/1e9
                ms=st.mean(row[key]['mean_ms'] for row in rows)
                rate=st.mean(row[key]['read_tb_s'] for row in rows)
                print(length,e,p,*(round(float(x),5) for x in (v/1e9,estimate,ms,rate)))
    print('PASS bandwidth archive')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tb-s',type=float,help='Override the bandwidth assumption for estimates only')
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main(parser.parse_args().tb_s)
