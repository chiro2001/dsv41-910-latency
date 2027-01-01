"""同一轮取八路最大值，分开复算主机计时和设备事件。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

ORDER=('list','tensor','tensor','list')*8
FIELDS=('wall_us','npu_us')


def require(valid,why):
    if not valid:
        raise ValueError(why)


def validate(rows):
    require(len(rows)==len(ORDER),'批数')
    for i,(row,mode) in enumerate(zip(rows,ORDER)):
        require(int(row['order'])==i and row['mode']==mode,'批次或顺序')
        for field in FIELDS:
            value=float(row[field])
            require(math.isfinite(value) and value>0,'计时非法')


def reduce_reports(samples):
    require(len(samples)==8 and sorted(s['rank']for s in samples)==list(range(8)), '八路缺失或重复')
    for report in samples:
        require(report['ok'] is True and report['rounds']==20,'本路校验或次数')
        validate(report['rows'])
    for i,mode in enumerate(ORDER):
        yield (i,mode,*(round(max(s['rows'][i][k] for s in samples),6)for k in FIELDS))


def summary(rows):
    validate(rows)
    for field in FIELDS:
        values=[float(r[field]) for r in rows]
        pairs=[(values[i+a],values[i+b])for i in range(0,len(ORDER),4)for a,b in ((0,1),(3,2))]
        differences=[x-y for x,y in pairs]
        yield (field,len(pairs),sum(x>0 for x in differences),*(round(v,4) for v in (
            median(x for x,y in pairs),median(y for x,y in pairs),median(x/y for x,y in pairs),
            median(differences),median(differences[::2]),median(differences[1::2]))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reduce',type=Path,help='读取八路探针输出目录并写出每批最大值')
    parser.add_argument('--data',type=Path,default=Path(__file__).with_name('tp_gather_batches.csv'))
    args=parser.parse_args()
    if args.reduce:
        data=list(reduce_reports([json.loads((args.reduce/f'bench{i}.json').read_bytes())for i in range(8)]))
        header=('order','mode',*FIELDS)
    else:
        with args.data.open() as f:
            data=list(summary(list(csv.DictReader(f))))
        header='clock pairs tensor_wins list_us tensor_us median_pair_ratio savings_us forward_us reverse_us'.split()
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(header)
    writer.writerows(data)


if __name__=='__main__':
    main()
