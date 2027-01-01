"""单设备复核 3–8 个请求的长短混排以及一个块内两个预填充请求的交界。"""
import csv
from itertools import accumulate
import json
import sys

from qli_mixed import View, need
from qli_mixed_probe import N, main
from qli_mixed_review import summarize


def shapes():
    for b in range(3,9):
        for tag,n in [('short',8192),('target',131072),('long',524288)]:
            starts=tuple(n+5*i+6 for i in range(b-1))
            sizes=(6,)*(b-1)+(N-6*(b-1),)
            end={'short':sizes[-1],'target':n-1,'long':n}[tag]
            yield f'{tag}{b}',sizes,starts+(end,)
    for i,split in enumerate(((139,1909),(6,384,1658),(6,6,1166,870),
                              (6,6,6,6,6,6,256,1756),(6,6,6,6,6,6,6,2006))):
        yield f'boundary{i}',split,tuple(131077+3*j for j in range(len(split)-2))+(131072,split[-1])


CASES=tuple((name,ends) for name,sizes,ends in shapes())
PREFIX={ends:tuple(accumulate(sizes,initial=0)) for name,sizes,ends in shapes()}
need(len(CASES)==len(PREFIX)==23,'样本数量或位置重复')


def view(ends):
    cu=PREFIX[ends]
    return View(0,N,tuple(range(len(ends))),cu,tuple(ends),(0,)*len(ends))


def check(rows):
    return list(summarize(rows,CASES,view,8))


if __name__=='__main__':
    if len(sys.argv)==1:
        main(CASES,view,'many_checks.jsonl',cross_check=True)
    elif len(sys.argv)==2:
        with open(sys.argv[1]) as f:
            records=check([json.loads(line) for line in f])
        w=csv.writer(sys.stdout,lineterminator='\n')
        w.writerow(['shape',*(f'end_{i+1}'for i in range(8)),'pitch','pad_rows','ld_tiles','ld_tail_tiles','matched'])
        w.writerows(records)
    else:
        raise SystemExit('无参数执行单设备探针，提供一个输入文件复核结果。')
