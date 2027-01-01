"""从脱敏分带和八路最慢窗口重算逐位资格、位置预测和直接配对中位数。"""
from pathlib import Path
from statistics import median
import csv,math,sys

if __package__:
    from . import checks as c
else:
    import checks as c

HERE=Path(__file__).resolve().parent
FULL,WIDTH,TILE,WORLD=c.FULL,c.WIDTH,c.TILE,c.WORLD
require=c.require
ACCURACY=('case order arm workers comparisons elements_checked peer_diff repeat_diff source_diff oracle_diff '
          'nonfinite first last different_rows different_elements ulp0 ulp1 ulp_gt1 max_ulp max_abs '
          'predicted_rows misses eligible').split()
BANDS='case arm start different_rows different_elements'.split()
WINDOWS='case a b number arm workers rounds last_diff npu_us wall_us'.split()
SUMMARY='case a b clock a_us b_us delta_us fwd_us rev_us pairs wins ratio saved_pct'.split()
SCHEMA={'accuracy.csv':ACCURACY,'bands.csv':BANDS,'segments.csv':WINDOWS,'summary.csv':SUMMARY}


def read(name):
    with (HERE/name).open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames==SCHEMA[name],'列定义不符 '+name)
        rows=list(reader)
    require(all(None not in r and None not in r.values() for r in rows),'存在缺失或多余列')
    return rows


def count(v):
    n=int(v)
    require(n>=0 and str(n)==v,'非规范计数')
    return n


def unpack_bands(bands):
    # 只存储有位差的 64 行区间。八路、正反序均已核对相同。
    index={(case,arm):([0]*(FULL//TILE),[0]*(FULL//TILE)) for case in c.CASES for arm in c.ARMS}
    expected=[]
    for r in bands:
        key=r['case'],r['arm']
        start,n,e=map(count,(r['start'],r['different_rows'],r['different_elements']))
        require(key in index and start%TILE==0 and start<FULL and 0<n<=TILE and n<=e<=n*WIDTH,
                '分带范围或差异计数错误')
        pos=(c.CASES.index(key[0]),c.ARMS.index(key[1]),start)
        require(not expected or pos>expected[-1],'分带重复或次序错误')
        expected.append(pos)
        rows,elems=index[key]
        rows[start//TILE],elems[start//TILE]=n,e
    return index


def coverage(samples,bands):
    sequence=c.sequence()
    require(len(samples)==len(sequence),'缺少正确性样本')
    index=unpack_bands(bands)
    passed=dict.fromkeys(c.ARMS,True)
    seen={}
    for r,(case,order,arm) in zip(samples,sequence):
        require((r['case'],r['order'],r['arm'])==(case,str(order),arm) and count(r['workers'])==WORLD,
                '形状、顺序或参与路数错误')
        names=c.labels(case,order,arm)
        comparisons=WORLD*len(names)
        require(count(r['comparisons'])==comparisons and count(r['elements_checked'])==comparisons*FULL*WIDTH,
                '比较覆盖或总位型数错误')
        for label in ('peer','repeat','source','oracle'):
            require(r[label+'_diff']==('0' if label in names else ''),'交叉、重复、源输入或整数解析检查错误')
        require(count(r['nonfinite'])==0,'存在非有限值')
        rows,elems=index[case,arm]
        nr,ne=sum(rows),sum(elems)
        require((nr,ne)==(count(r['different_rows']),count(r['different_elements'])),'分带与整幅统计不一致')
        first,last=int(r['first']),int(r['last'])
        if nr:
            nz=[i for i,n in enumerate(rows) if n]
            require(0<=first<=last<FULL and (first//TILE,last//TILE)==(nz[0],nz[-1])
                    and nr<=last-first+1 and rows[nz[0]]<=TILE-first%TILE
                    and rows[nz[-1]]<=last%TILE+1,'首末行与分带不一致')
        else:
            require(first==last==-1,'无位差时位置须为 -1')
        u0,u1,u2,m=[count(r[k]) for k in ('ulp0','ulp1','ulp_gt1','max_ulp')]
        ab=float(r['max_abs'])
        require(u0+u1+u2==ne and m<65536 and math.isfinite(ab) and ab>=0 and
                (m==0)==(ab==0) and (m>1)==bool(u2) and (m>0)==bool(u1+u2),'ULP 或绝对误差错误')
        stats=(nr,ne,first,last,u0,u1,u2,m,ab)
        require(seen.setdefault((case,arm),stats)==stats,'正反序位差统计不同')
        p=c.prediction(arm,case,{'row_bands':rows})
        require(all(count(r[k])==v for k,v in p.items()),'位置预测与分带不符')
        # 计时资格只由真实逐位对照决定，不依赖 16 段模型。
        require(not ne or (case!='integer' and arm!=c.REF),'整数参考或基线有误')
        passed[arm] &= ne==0
    require(all(r['eligible']==str(int(passed[r['arm']])) for r in samples),'计时资格与逐位复核矛盾')
    return passed


def paired(case,a,b,rows,clock):
    pairs=[]
    for i in range(0,len(rows),2):
        x,y=float(rows[i][clock]),float(rows[i+1][clock])
        require(all(math.isfinite(v) and v>0 for v in (x,y)),'计时必须为正且有限')
        forward=rows[i]['arm']==a
        if not forward:
            x,y=y,x
        pairs.append((x,y,forward))
    f=[x-y for x,y,forward in pairs if forward]
    r=[x-y for x,y,forward in pairs if not forward]
    require(len(f)==len(r)==8,'正反配对数不符')
    def fmt(x):
        return format(x,'.6f')
    return dict(case=case,a=a,b=b,clock=clock,
                a_us=fmt(median(x for x,y,_ in pairs)),b_us=fmt(median(y for x,y,_ in pairs)),
                delta_us=fmt(median(x-y for x,y,_ in pairs)),fwd_us=fmt(median(f)),rev_us=fmt(median(r)),
                pairs=str(len(pairs)),wins=str(sum(x>y for x,y,_ in pairs)),
                ratio=fmt(median(x/y for x,y,_ in pairs)),saved_pct=fmt(median(100*(x-y)/x for x,y,_ in pairs)))


def compare(windows,gate):
    sequence=[s for s in c.schedule(gate) if s[3]>=0]
    require(len(windows)==len(sequence),'计时窗口缺失或额外计时')
    for row,key in zip(windows,sequence):
        observed=row['case'],row['a'],row['b'],count(row['number']),row['arm']
        require(observed==key and count(row['workers'])==WORLD and count(row['rounds'])==c.ROUNDS
                and count(row['last_diff'])==0,'窗口次序、路数、调用数或末样本错误')
    block=len(''.join(c.BLOCKS))
    table=[]
    for start in range(0,len(sequence),block):
        case,a,b,_,_=sequence[start]
        for clock in ('npu_us','wall_us'):
            table.append(paired(case,a,b,windows[start:start+block],clock))
    return table


def audit():
    gate=coverage(read('accuracy.csv'),read('bands.csv'))
    table=compare(read('segments.csv'),gate)
    require(read('summary.csv')==table,'汇总与配对复算不一致')
    return gate,table


if __name__=='__main__':
    _,table=audit()
    writer=csv.DictWriter(sys.stdout,fieldnames=SUMMARY,lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
