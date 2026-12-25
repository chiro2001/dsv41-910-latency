"""Export relative device times only. Pass a directory with one Level0 capture."""
from pathlib import Path
from decimal import Decimal
import csv,sys
filename,=Path(sys.argv[1]).glob("*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
with filename.open() as fp:
    fields=['Name','Start Time(us)','Duration(us)','Block Num','Mix Block Num']
    out=csv.DictWriter(sys.stdout,fieldnames=fields,extrasaction="ignore")
    out.writeheader()
    for i,row in enumerate(csv.DictReader(fp)):
        start=Decimal(row[fields[1]].strip())
        if i==0:base=start
        row[fields[1]]=format(start-base,'.3f')
        out.writerow(row)
