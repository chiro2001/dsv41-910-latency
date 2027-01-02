"""按同一批请求核对专家图实际覆盖，比较两次诊断的主流事件。"""
import csv
import sys

from decode_clock import load, summary
from memory import ROOT
from stream_rates import ORDER, load as streams


FIELDS = ('case sessions matched eager_calls target_rows draft_rows drafts verified accepted '
          'joint_frames tail_frames audit_joint audit_tail errors').split()
RESULT = ('sessions frames native_mean_ms candidate_mean_ms native_p95_ms candidate_p95_ms '
          'saved_ms target_saved_ms query_saved_ms other_saved_ms').split()


def read():
    with (ROOT / 'projection_checks.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('核验列错误')
        for row in reader:
            yield {k: int(v) for k, v in row.items()}


def coverage(rows, reference):
    # 专用于本组实际输入。最早一批流完成后只剩一条，不能推广到任意连续批处理。
    records = list(rows)
    expected = (1, 1, 1, 1, 8, *ORDER)
    if [r['case'] for r in records] != list(range(len(expected))):
        raise ValueError('请求批次顺序或数量错误')
    frames = {}
    for r, b in zip(records, expected):
        i, d = r['case'], r['drafts']
        if (set(r) != set(FIELDS) or any(type(x) is not int or x < 0 for x in r.values())
                or r['sessions'] != b or r['matched'] != b or r['errors'] or d == 0
                or not 0 <= r['accepted'] <= r['verified'] <= d*5):
            raise ValueError('请求、投机或位型核验失败')
        if i == 4:
            # 冷混合批不是全员同步解码，不能从返回序列推回图内覆盖。
            if (r['eager_calls'] <= 0 or r['target_rows'] <= 0 or r['draft_rows'] <= 0
                    or any(r[k] for k in ('joint_frames', 'tail_frames', 'audit_joint', 'audit_tail'))):
                raise ValueError('冷混合批须独立记录')
            continue
        if r['eager_calls'] or r['verified'] != d*5:
            raise ValueError('纯解码覆盖变化')
        joint, tail = r['joint_frames'], r['tail_frames']
        if (joint < 2 or (joint, tail) != (r['audit_joint'], r['audit_tail'])
                or joint*b + tail != d+b or (b == 1 and tail)):
            raise ValueError('主图与双算回放数不符')
        if r['target_rows'] != (d+b)*40*6*6 or r['draft_rows'] != (d+2*b)*3*5*3:
            raise ValueError('按有效 token 计算的专家行数不符')
        if i >= 5:
            base = [x for x in reference if x.run == 3201 and x.case == i]
            if (len(base) != b or sum(x.intervals for x in base) != d
                    or any(x.joint_intervals + 1 != joint or x.batch_accepted != r['accepted']
                           or x.sessions != b for x in base)
                    or max(x.intervals for x in base) + 1 != joint + tail):
                raise ValueError('逐流发出与回放计数不符')
            if frames.setdefault(b, joint) != joint:
                raise ValueError('正反序计数不符')
    return frames


def compare(counts, native, candidate):
    def metrics(data):
        return {(b, k): (n, avg, hi) for b, k, n, avg, mid, hi in summary(data)}
    baseline, trial = metrics(native), metrics(candidate)
    for b in (1, 2, 4, 8):
        for key in ('span', 'query', 'target'):
            if baseline[b, key][0] != counts[b] or trial[b, key][0] != counts[b]:
                raise ValueError('事件数与满员帧数不一致')
        def saving(key):
            return round(baseline[b, key][1] - trial[b, key][1], 6)
        _, x, px = baseline[b, 'span']
        _, y, py = trial[b, 'span']
        rest = round(saving('span') - saving('query') - saving('target'), 6)
        yield (b, counts[b], x, y, px, py, saving('span'), saving('target'), saving('query'), rest)


def mixed_counts(reference):
    """独立核对同批原生热请求的共同区间数，含第一帧。"""
    base = [x for x in reference if x.run == 3201]
    if len(base) != sum(ORDER):
        raise ValueError('缺少热档原生对照')
    sizes = {}
    for i, b in enumerate(ORDER, 5):
        batch = [x for x in base if x.case == i]
        if len(batch) != b or any(x.sessions != b for x in batch):
            raise ValueError('原生入队会话数不符')
        size = batch[0].joint_intervals + 1
        if sizes.setdefault(b, size) != size or any(x.joint_intervals + 1 != size for x in batch):
            raise ValueError('共同帧数不符')
    return sizes


if __name__ == '__main__':
    if sys.argv[1:] == ['--mixed']:
        sizes = mixed_counts(list(streams()))
        candidate = 'projection_mixed_frames.csv'
    elif sys.argv[1:] == ['--tuned']:
        sizes = mixed_counts(list(streams()))
        candidate = 'projection_tuned_frames.csv'
    elif not sys.argv[1:]:
        sizes = coverage(read(), list(streams()))
        candidate = 'projection_frames.csv'
    else:
        raise SystemExit('仅支持 --mixed、--tuned 或不带参数')
    result = list(compare(sizes, load(), load(candidate)))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT)
    writer.writerows(result)
