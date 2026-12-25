"""Inspect real rank overlap and stalls around the A3 GMMs."""
import csv
import statistics as st
import sys
from pathlib import Path


def read(path):
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            t = r["Start Time(us)"].strip()
            sec, tail = t.split(".")
            rows.append((r["Name"], int(sec)*1000+int(tail[:3].ljust(3, "0")), float(r["Duration(us)"])))
    out = []
    for j, (name, start, dur) in enumerate(rows):
        if name != "lx_sparse_pack":
            continue
        area = rows[j-8:j+17]
        root = next(r for r in area if r[0].startswith("aclnnMm_"))
        quant = [r for r in area if r[0].startswith("aclnnQuantMatmul")][:2]
        a,b = [r for r in area if r[0].startswith(("lx_sparse_gemm","lx_stream_gemm"))][:2]
        tails = [r for r in area if r[0].startswith("lx_sparse_merge")]
        assert len(tails) >= 2
        add = next(r for r in area if r[0].startswith("aclnnAdd_"))
        s = quant[1]
        delta = (s[1]-a[1])/1000
        out.append(dict(index=len(out), pack=dur, g1=a[2], g2=b[2], shared1=quant[0][2], shared2=s[2],
                        moe_us=(add[1]-root[1])/1000+add[2], delta=delta,
                        finish_gap=delta+s[2]-a[2], sum=a[2]+b[2], start=a[1],
                        shared_first=int(s[1] <= a[1])))
    return out


def summary(rows):
    keys="g1 g2 shared1 shared2 moe_us delta finish_gap sum shared_first".split()
    return dict(count=len(rows), **{k:round(st.mean(r[k] for r in rows),3) for k in keys})


if __name__=="__main__":
    prefix = Path(sys.argv[1] if len(sys.argv)>1 else "../results/tpbank3")
    a,b = [read(prefix.with_suffix(suffix)) for suffix in (".kernels.csv",".rank1.csv")]
    assert len(a)==len(b)
    for label, pair in (("target", [(x,y) for x,y in zip(a,b) if x["g1"]>100]),
                        ("draft", [(x,y) for x,y in zip(a,b) if x["g1"]<=100])):
        if len(pair)<2:
            continue
        for rank in (0,1):
            rows = [r[rank] for r in pair]
            print(label, rank, summary(rows))
            for group in (0,1):
                sub = [r for r in rows if r["shared_first"]==group]
                if sub:
                    print("  shared_first", group, summary(sub))
        for key in ("g1","g2","sum","moe_us"):
            dif = sorted(y[key]-x[key] for x,y in pair)
            print("rank1-rank0",key,"avg/p10/p50/p90/max", [round(z,2) for z in (st.mean(dif),dif[len(dif)//10],st.median(dif),dif[len(dif)*9//10],dif[-1])])
