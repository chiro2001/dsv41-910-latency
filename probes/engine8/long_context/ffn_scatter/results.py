"""从合成输入的八路汇总重算配对时长。"""
from pathlib import Path
import csv
import sys
from .checks import (WORLD, WIDTH, HALF, FULL, CASES, ORDERS, FRAMES, BLOCKS, CROSS,
                     SAME, ORACLE, REPEAT, require)
from .review import paired

HERE=Path(__file__).resolve().parent
KEYS='native candidate delta_us fwd_us rev_us pairs wins ratio'.split()


def read(name):
    with (HERE/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def coverage(rows):
    expected=[(c,n,i,k)for c in CASES for n,i in FRAMES for k in ORDERS]
    require(len(rows)==len(expected),'同形检查数量')
    for r,(c,n,i,k) in zip(rows,expected):
        require((r['case'],int(r['rows']),int(r['start']),r['order'])==(c,n,i,k),'对照缺失')
        count=len(SAME)+(len(ORACLE) if c=='integer' else 0)+(len(REPEAT) if k=='BA' else 0)
        # 每路有四个仅覆盖本路行数的局部比较，其他比较均为完整张量。
        elements=(WORLD*(count-4)+4)*n*WIDTH
        require(int(r['workers'])==WORLD and int(r['checks'])==WORLD*count
                and int(r['elements'])==elements and int(r['different'])==int(r['nonfinite'])==0,
                '同形检查未通过')


def cross(rows):
    expected=[(c,k) for c in CASES for k in CROSS]
    require(len(rows)==len(expected),'跨长度样本数')
    saved={}
    for r,(c,k) in zip(rows,expected):
        require((r['case'],r['path'])==(c,k) and int(r['workers'])==WORLD
                and int(r['nonfinite'])==0,'跨长度检查范围')
        a,b,n,d=(int(r[x]) for x in ('first','last','different_rows','different_elements'))
        if n==0:
            require(a==b==-1 and d==0,'跨长度零差异统计')
        else:
            require(c!='integer' and 0<=a<=b<FULL and 0<n<=b-a+1 and n<=d<=n*WIDTH,
                    '跨长度范围或整数对照错误')
        tag=c,k in ('ar','rs')
        require(saved.setdefault(tag,(a,b,n,d))==(a,b,n,d),'跨长度两条路径的统计出现矛盾')


def compare(rows):
    order=''.join(BLOCKS)
    require(len(rows)==2*len(order),'计时覆盖')
    for j,n in enumerate((HALF,FULL)):
        group=rows[j*len(order):(j+1)*len(order)]
        for i,r in enumerate(group):
            require((int(r['rows']),int(r['number']),r['arm'],int(r['workers']))==(n,i,order[i],WORLD),
                    '配对乱序')
        for key in ('wall_us','npu_us'):
            p=paired([float(r[key])for r in group])
            yield [n,key,*(round(p[k],6) for k in KEYS)]


if __name__=='__main__':
    coverage(read('same.csv'))
    cross(read('cross.csv'))
    result=list(compare(read('segments.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['rows','clock',*KEYS])
    w.writerows(result)
