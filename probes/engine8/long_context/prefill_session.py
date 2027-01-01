"""按同一实例、同一形状共享原生对照，多候选必须分别具备校验记录。"""
from collections import defaultdict
from itertools import chain

import qli_tp
import tp_finalize


def require(ok,why):
    if not ok:
        raise ValueError(why)


def schedule(candidates, shapes, *, repeats=1):
    names=list(candidates)
    require(names and len(names)==len(set(names)), '候选名')
    require(all(isinstance(k,str) and k.isidentifier() and k not in ('baseline','warm') for k in names), '候选名')
    require(all(c and len(set(c))==len(c) and all(m.isidentifier() for m in c)
                for c in candidates.values()),'组件')
    require(len({tuple(c) for c in candidates.values()})==len(names), '候选重复')
    require(1<=repeats<=4 and shapes and tuple(shapes[0])==(8192,1,64), '计划首项或轮数')
    require(len(set(map(tuple,shapes)))==len(shapes),'形状重复')
    steps=[('warm','warm',128,1,64,-1)]
    for length,batch,out in shapes:
        require(length in (8192,131072,524288) and batch in (1,2,4,8)
                and out in ((64,) if length==8192 else (256,1024)), '请求矩阵')
        def add(name,mode,i=-1):
            steps.append((name,mode,length,batch,out,i))
        add('baseline','control')
        for label in names:
            add(label,'check')
            add(label,'on')
        if length==8192:
            continue
        for i in range(repeats):
            order=names[i%len(names):]+names[:i%len(names)]
            add('baseline','control',i)
            for label in chain(order,reversed(order)):
                add(label,'on',i)
            add('baseline','control',i)
    return steps


def check_plan(steps, candidates):
    controls=set()
    checks=set()
    for i,(label,mode,length,batch,out,period) in enumerate(steps):
        if not i:
            require((label,mode,length,batch,out,period)==('warm','warm',128,1,64,-1),'预热')
            continue
        key=length,batch,out
        if mode=='control':
            require(label=='baseline','原生对照')
            controls.add(key)
        else:
            require(key in controls and label in candidates,'缺少同形状原生对照')
            if mode=='check':
                require(period==-1,'禁止双算计时')
                checks.add((key,label))
            else:
                require(mode=='on' and (key,label) in checks,'缺少该候选同形状校验')
    require(checks=={(k,n) for k in controls for n in candidates},'候选未覆盖')


class Manager:
    def __init__(self,candidates,steps,modules):
        check_plan(steps,candidates)
        self.candidates=candidates
        self.steps=steps
        self.modules=modules
        require(set(modules)==set(chain.from_iterable(candidates.values())),'插件清单')
        self.armed=None
        self.previous=0

    def spec(self,i,mode,length,batch):
        require(type(i) is int and 0<i<len(self.steps),'请求编号')
        label,m,l,b,out,cycle=self.steps[i]
        require((m,l,b)==(mode,length,batch), '请求参数漂移')
        mods=tuple(self.modules) if mode=='control' else tuple(self.candidates[label])
        return label,mods

    def arm(self,worker,i,mode,length,batch):
        label,mods=self.spec(i,mode,length,batch)
        require(self.armed is None and self.previous+1==i,'请求并发或乱序')
        self.armed=i,label,mods
        for name in mods:
            self.modules[name].arm(worker,i,mode,length,batch)
        return dict(label=label,modules=mods)

    def seal(self,worker,i):
        require(self.armed and self.armed[0]==i,'收尾序号错误')
        _,label,mods=self.armed
        records={m:self.modules[m].seal(worker,i) for m in reversed(mods)}
        self.previous=i
        self.armed=None
        return dict(rank=int(worker.rank),label=label,case=i,records=records)

    def validate(self,reports,i,mode,length,batch):
        label,mods=self.spec(i,mode,length,batch)
        require(sorted(r['rank'] for r in reports)==list(range(8)),'通信路不全')
        for r in reports:
            require(r['label']==label and r['case']==i and set(r['records'])==set(mods),'组件激活状态')
            require(all(x['rank']==r['rank'] for x in r['records'].values()),'路号错位')
        for m in mods:
            require(self.modules[m].validate([r['records'][m] for r in reports],
                    i,mode,length,batch) is not False,'插件校验失败 '+m)
        return True


MODES=('control','check','on')

class Gate:
    """所有状态均在调用窗口外管理。双算失败立即阻止该形状下一次候选。"""
    def __init__(self,cases,modes):
        self.pending=None
        self.step=0
        self.cases=cases
        self.modes=modes
        self.registry=defaultdict(set)
        self.data={}
        require(len(cases)==len(modes) and modes[0]=='warm' and cases[0]==[128,1,64],'warm')

    def start(self,i):
        require(i==self.step and self.pending is None,'out of order')
        mode=self.modes[i]
        key=tuple(self.cases[i])
        if i:
            require(mode in MODES,'mode')
            require(set(MODES[:MODES.index(mode)])<=self.registry[key], 'missing control or check')
        self.pending=i
        return mode

    def finish(self,i,requests,counters):
        require(i==self.pending,'unarmed')
        key=tuple(self.cases[i])
        length,batch,n=key
        require(len(requests)==batch and len({r['prompt_hash']for r in requests})==batch,'batch')
        require(all(len(r['tokens'])==n and r['cached']==0 for r in requests),'cold miss or length')
        require(counters['vllm:num_preemptions']==0,'preemption')
        drafts,proposed,verified,accepted=[counters['vllm:spec_decode_num_'+s] for s in
                                        ('drafts','draft_tokens','verified_tokens','accepted_tokens')]
        require(0<=accepted<=verified==proposed==drafts*5 and drafts>0,'K5')
        rec=[(r['prompt_hash'],r['cached'],r['output_hash'],tuple(r['tokens'])) for r in requests]
        pair=(rec,dict(counters))
        if i:
            if key in self.data:
                expected,base=self.data[key]
                require(expected==rec,'output or request changed')
                require(base==counters,'speculative or cache counts changed')
            else:
                require(self.modes[i]=='control','control first')
                self.data[key]=pair
            self.registry[key].add(self.modes[i])
        self.pending=None
        self.step+=1

    def complete(self):
        require(self.pending is None and self.step==len(self.cases) and self.data,'incomplete')
        require(all(set(MODES)==m for m in self.registry.values()),'incomplete modes')


CANDIDATES={'query':['index'],'finalize':['gather'],'both':['index','gather']}
STEPS=schedule(CANDIDATES,[(8192,1,64),(131072,1,256)])
SESSION=Manager(CANDIDATES,STEPS,{'index':qli_tp,'gather':tp_finalize})


def request_gate():
    return Gate([list(step[2:5]) for step in STEPS],[step[1]for step in STEPS])


class WorkerExtension:
    """每个工作进程一份。只在模型空闲且八路都就绪时调用。"""
    def lab_arm(self,case,mode,length,batch):
        result=SESSION.arm(self,case,mode,length,batch)
        return dict(rank=int(self.rank),state=result)

    def lab_seal(self,case):
        return SESSION.seal(self,case)
