"""对整批数据逐项复核，按每个请求的时间计算中位数和最近秩 P95。"""
from collections import defaultdict
import csv
from math import ceil, isfinite
from statistics import median
import sys

from compact_compare import HERE, compare, normalize, require

HEADER=('run sessions candidate requests ttft_median_ms ttft_p95_ms tpot_p95_ms '
        'first_second_p95_ms median_ratio ttft_p95_ratio tpot_p95_ratio').split()


def p95(xs):
    return sorted(xs)[ceil(0.95*len(xs))-1]


def aggregate(runs,requests):
    require(list(compare(runs)),'缺少配对')
    yield from request_metrics(runs,requests)


def request_metrics(runs,requests):
    samples=defaultdict(list)
    for r in requests:
        key=int(r['run']),int(r['case'])
        t,g,d=(float(r[k])for k in ('ttft_ms','first_second_ms','decode_ms'))
        count=int(r['bursts'])
        require(all(map(isfinite,(t,g,d))) and t>0 and 0<=g<=d and d>0 and
                2<=count<=256,'请求时长或发出次数不合法')
        samples[key].append((int(r['position']),t,d/255,g,count))
    groups=defaultdict(list)
    for raw in runs:
        row=normalize(raw)
        n,case,b=row['run'],row['case'],row['sessions']
        group=samples.pop((n,case),[])
        require([x[0]for x in group]==list(range(1,b+1)),'请求顺序或个数不符')
        require(sum(x[-1]-1 for x in group)==row['intervals'],'非空返回次数错误')
        require(all(x[1]+255*x[2]<=row['elapsed_s']*1000+1 for x in group),'超过整批时长')
        for j,key in ((1,'ttft'),(2,'tpot')):
            values=[x[j]for x in group]
            for name,f in (('min',min),('max',max)):
                require(abs(f(values)-row[f'{key}_{name}_ms'])<1e-5,'极值不符')
        groups[n,b,row['candidate']].extend(group)
    require(not samples,'出现其他批次')
    def metrics(values):
        t=[x[1]for x in values]
        return median(t),p95(t),p95([x[2]for x in values]),p95([x[3]for x in values])
    for (n,b,arm),values in groups.items():
        ref=metrics(groups[n,b,'baseline'])
        v=metrics(values)
        ratio=[v[i]/ref[i] for i in range(3)]
        yield (n,b,arm,len(values),*(round(x,6)for x in (*v,*ratio)))


if __name__=='__main__':
    def read(name):
        with (HERE/name).open(encoding='utf-8')as f:
            return list(csv.DictReader(f))
    rows=list(aggregate(read('compact_runs.csv'),read('compact_requests.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(rows)
