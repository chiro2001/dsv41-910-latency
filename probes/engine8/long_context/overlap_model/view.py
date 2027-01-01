"""把双块调度的标量模型写为可离线打开的交互网页。"""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json,sys
from .calibrate import RUNS,frames_for
from .schedule import schedule,validate,estimate,need,MODES,ROOT


def data():
    models={}
    for n,length in RUNS:
        frames=frames_for(n,length)
        for mode in MODES[n]:
            if mode in ('free','serial','front'):continue
            for direct in ((False,) if mode=='one' else (False,True)):
                groups=defaultdict(list)
                for a,b in zip(frames[::2],frames[1::2],strict=True):
                    plan=schedule(a,b,mode,forward_only=direct)
                    validate(plan)
                    for stage in plan:
                        if stage.right:
                            t,j,_,x=stage.left
                            _,i,_,y=stage.right
                            groups[i,t,j].append((x,y,min(x,y)))
                rows=[]
                for (i,t,j),v in sorted(groups.items()):
                    rows.append([i,t,j,len(v),*[round(mean(col),7)for col in zip(*v,strict=True)]])
                ref=estimate(frames,mode,forward_only=direct)
                need(sum(r[3]for r in rows)==ref.windows and
                     abs(sum(r[3]*r[6]for r in rows)-ref.saved)<.01,'分层工时与总调度不符')
                key=f'{length//1024}/{mode}/{int(direct)}'
                models[key]=dict(run=n,pairs=len(frames)//2,rows=rows,serial=round(ref.base,6),
                                 ideal=round(ref.saved,6),count=ref.windows)
    return models


def render():
    layout=(ROOT/'layout.html').read_text(encoding='utf-8')
    need(layout.count('__MODELS__')==1,'页面数据入口错误')
    payload=json.dumps(data(),allow_nan=False,separators=(',',':'))
    return layout.replace('__MODELS__',payload)


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('参数应为输出 HTML 文件路径')
    with Path(sys.argv[1]).open('x',encoding='utf-8')as f:f.write(render())
