"""在合成的四行查询簇和跨核归并段上复核单路转换，独立测主机开销。"""
import argparse
import math
from statistics import median
from time import perf_counter_ns

from qli_fast import fast_plan
from qli_mixed import convert, gather_map, need
from qli_mixed_probe import CASES, full_view
from test_qli_fast import capture, FIELDS


def compare():
    jobs=[]
    for name,ends in CASES:
        source=full_view(ends)
        key=capture(source.cu,source.ends)
        parts=convert(key[2]+(0,)*160,*key[:2])
        pitch,remap=gather_map(parts)
        for rank,want in enumerate(parts):
            got,p,m=fast_plan(key,rank)
            need((p,m)==(pitch,remap) and all(getattr(got,k)==getattr(want,k) for k in FIELDS),
                 f'参考布局不匹配 {name} 分片 {rank}')
            jobs.append((key,rank))
    return jobs


def measure(rounds):
    jobs=compare()
    elapsed=[]
    for r in range(rounds):
        for key,rank in (jobs if r%2==0 else reversed(jobs)):
            begin=perf_counter_ns()
            fast_plan(key,rank)
            elapsed.append((perf_counter_ns()-begin)/1000)
    elapsed.sort()
    return (len(elapsed),median(elapsed),*(elapsed[math.ceil(len(elapsed)*p)-1] for p in (0.95,0.99)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,default=20)
    args=parser.parse_args()
    need(1<=args.rounds<=500,'轮数越界')
    print('转换数 %d，P50 %.1f µs，P95 %.1f µs，P99 %.1f µs' % measure(args.rounds))
