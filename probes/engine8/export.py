"""Resolve one post-timing capture, write a minimal relative-time CSV."""
import csv
from decimal import Decimal
from pathlib import Path
import sys


def export(folder,dst):
    if not list(folder.rglob('kernel_details.csv')):
        from torch_npu.profiler.profiler import analyse
        analyse(str(folder))
    path,=folder.rglob('kernel_details.csv')
    fields=['Name','Start Time(us)','Duration(us)','Block Num','Mix Block Num']
    with path.open(encoding='utf-8-sig') as f, dst.open('x',newline='') as g:
        writer=csv.DictWriter(g,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        for i, row in enumerate(csv.DictReader(f)):
            start=Decimal(row[fields[1]].strip())
            if not i:
                base=start
            row[fields[1]]=format(start-base,'.3f')
            writer.writerow(row)


if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
