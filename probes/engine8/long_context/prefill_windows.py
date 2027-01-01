"""从相同设备主流的非末块样本核对时长范围，不合并不同域。"""
import csv
from pathlib import Path
from math import isfinite
from prefill_edges import report,require

PAIRS=(('start','inputs_in'),('inputs_in','inputs_out'),('inputs_out','model_in'),
       ('model_in','body_in'),('body_in','body_out'),('body_out','model_out'),
       ('propose_in','propose_out'))


def validate(edges,windows):
    require(list(report(edges)),'缺少完整预填充记录')
    expected=[(n,a,b)for n in (8192,131072,524288)for a,b in PAIRS]
    require([(int(r['input']),r['begin'],r['end'])for r in windows]==expected,'时段或顺序')
    for r in edges:
        if r['clock']!='device':continue
        n=int(r['input'])
        require(int(r['with_spec'])==1,'非末块也启用投机')
        frames=n//2048-1
        durations={}
        for w in (q for q in windows if int(q['input'])==n):
            require(int(w['frames'])==frames,'非末块数量')
            for clock in ('device','host'):
                lo,med,hi,total=[float(w[f'{clock}_{k}_ms'])for k in ('min','median','max','sum')]
                require(all(isfinite(x) for x in (lo,med,hi,total))and 0<=lo<=med<=hi,'窗口分布')
                k=frames//2
                require(k*lo+(k+1)*med-.001<=total<=(k+1)*med+k*hi+.001,'中位数与总时长不符')
                if clock=='device':durations[w['begin']]=total
        for key,parts in [('host_input',['start','inputs_in','inputs_out']),
                          ('embedding',['model_in']),('body',['body_in']),
                          ('norm',['body_out']),('draft',['propose_in'])]:
            require(sum(durations[x]for x in parts)<=float(r[key+'_ms'])+.01,'非末块超过对应全部时长')
    return True


if __name__=='__main__':
    def read(name):
        with Path(__file__).with_name(name).open(encoding='utf-8')as f:return list(csv.DictReader(f))
    validate(read('prefill_edges.csv'),read('prefill_windows.csv'))
