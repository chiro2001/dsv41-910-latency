"""用两个公开 CSV 复核单请求的预填充分块差异。仅需 Python 标准库。"""
from pathlib import Path
import csv
import re

HERE = Path(__file__).resolve().parent
LENGTH = 131072
COPIES = 8
CHECKS = 'order window layer stage copies rows elements first changed_rows changed_elements_min changed_elements_max'.split()
OUTPUT = ('prompt generated min_steps_2048 min_steps_4096 bursts_2048 bursts_4096 '
          'rounds_2048 rounds_4096 proposed_2048 proposed_4096 verified_2048 verified_4096 '
          'accepted_2048 accepted_4096 first_output first_burst').split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def protocol():
    """依检查点的观察顺序列出合法位置。采样边界没有对应模型层。"""
    edges = (*range(4), *range(2044,2052), *range(4092,4096))
    index = ('raw_indices','ordered_indices','index_count')
    for window in ('prefix','tail'):
        for layer in (0,2,8,14,19,39):
            if layer == 39 and window == 'prefix':
                continue
            stages = [] if layer == 39 else ['entry','attention_input']
            if layer in (2,8,14):
                stages.extend(index)
            if layer != 39:
                stages.extend(('query','sparse_output','attention_output','expert_input','ffn_output'))
            stages.extend(('residual','mix'))
            for stage in stages:
                full = layer == 0 or stage in index or (layer==19 and stage in ('residual','mix'))
                positions = range(4096) if full else edges
                yield window,layer,stage,(positions if window=='prefix' else range(LENGTH-4,LENGTH))
    yield 'tail',-1,'sampling_scores',range(LENGTH-1,LENGTH)
    for stage in ('verification_input','verification_scores'):
        yield 'verify',-1,stage,range(LENGTH,LENGTH+6)


def read(path, columns):
    with path.open(encoding='utf-8',newline='') as handle:
        reader = csv.reader(handle,strict=True)
        require(next(reader,None)==columns, '列名或列顺序异常')
        records=[]
        for row in reader:
            require(len(row)==len(columns), '列数异常')
            data=dict(zip(columns,row))
            for name,value in data.items():
                if name not in ('stage','window'):
                    require(re.fullmatch(r'-1|0|[1-9][0-9]{0,9}',value), '需要规范整数')
                    data[name]=int(value)
            records.append(data)
    return records


def validate(records,outputs):
    require(len(records)==len(list(protocol()))==113, '检查点覆盖不全')
    ordered=sorted(records,key=lambda r:r['order'])
    widths={}
    for i,(r,spec) in enumerate(zip(ordered,protocol()),1):
        window,layer,stage,positions=spec
        require((r['order'],r['window'],r['layer'],r['stage'])==(i,window,layer,stage),
                '观察顺序、窗口或阶段不一致')
        rows,total,d=r['rows'],r['elements'],r['changed_rows']
        first,lo,hi=r['first'],r['changed_elements_min'],r['changed_elements_max']
        require(r['copies']==COPIES and rows==len(positions) and total>0 and total%rows==0, '行或元素覆盖异常')
        width=total//rows
        require(widths.setdefault(stage,width)==width, '同一阶段每行元素数改变')
        require(stage in ('query','sparse_output') or lo==hi, '共享检查点元素差异数不一致')
        require(0<=d<=rows and d<=lo<=hi<=d*width, '差异计数不可能')
        if d:
            require(first in positions and positions.index(first)+d<=rows, '首差位置不在可用范围')
        else:
            require(first==-1, '无差异时首差必须为空')
    require(widths['sampling_scores']==widths['verification_scores'] and
            widths['raw_indices']==widths['ordered_indices']==512 and
            widths['verification_input']==widths['index_count']==1, '索引或采样覆盖异常')
    require(len(outputs)==2 and [r['prompt'] for r in outputs]==[8192,LENGTH], '缺失或重复请求对')
    for r in outputs:
        n=r['generated']
        require(n==(64 if r['prompt']==8192 else 256), '生成长度异常')
        for budget in (2048,4096):
            def col(key):
                return r[key+'_'+str(budget)]
            require(col('min_steps')*budget==r['prompt'] and 0<col('rounds')<n
                    and col('bursts')==1+col('rounds'), '分块或发出覆盖异常')
            require(col('proposed')==5*col('rounds')==col('verified') and
                    0<=col('accepted')<=col('verified') and n<=col('bursts')+col('accepted')<=n+5,
                    '推测计数不一致')
        a,b=r['bursts_2048'],r['bursts_4096']
        require(-1<=r['first_output']<n and -1<=r['first_burst']<min(a,b)
                and (r['first_burst']!=-1 or a==b), '首次发出或输出差异异常')
    first_input=next(r['first'] for r in ordered if r['stage']=='verification_input')
    require((first_input==LENGTH)==(outputs[-1]['first_output']==0), '首个生成结果与首轮验证输入矛盾')
    return ordered


def calculate(records,outputs):
    checked=validate(records,outputs)
    by_key={(r['window'],r['layer'],r['stage']):r for r in checked}
    changed=[r for r in checked if r['window']=='prefix' and r['layer']==0 and r['changed_rows']]
    require(changed, '第 0 层没有观测差异')
    earliest=min(r['first'] for r in changed)
    return dict(observation=changed[0],position=earliest,
                stages=[r['stage'] for r in changed if r['first']==earliest],
                indices=[by_key['prefix',2,s] for s in ('raw_indices','ordered_indices','index_count')],
                sampling=[by_key['tail',-1,'sampling_scores'],by_key['verify',-1,'verification_input'],
                          by_key['verify',-1,'verification_scores']],outputs=outputs)


def describe(r):
    lo,hi=r['changed_elements_min'],r['changed_elements_max']
    count=str(lo) if lo==hi else f'{lo}–{hi}'
    first='无' if r['first']==-1 else str(r['first'])
    return f"{r['stage']} 首差 {first}，行 {r['changed_rows']}/{r['rows']}，元素 {count}/{r['elements']}"


def main():
    result=calculate(read(HERE/'chunk_checks.csv',CHECKS), read(HERE/'chunk_generation.csv',OUTPUT))
    print('第 0 层首个有差异的检查点为',describe(result['observation']))
    print(f"第 0 层最小差异位置为 {result['position']}，涉及 " + ', '.join(result['stages']))
    for item in result['indices']:
        print('第 2 层',describe(item))
    for item in result['sampling']:
        print('采样与验证',describe(item))
    print('下列序号从 0 起，−1 表示没有差异。')
    for r in result['outputs']:
        print(f"{r['prompt']} 行，发出 {r['bursts_2048']} → {r['bursts_4096']} 次，"
              f"首差序号 {r['first_burst']}，输出首差位置 {r['first_output']}，"
              f"接受 {r['accepted_2048']} → {r['accepted_4096']}")


if __name__=='__main__':
    main()
