"""用分段诊断和一个全局系数估算首批阈值的损失，先冻结再与无时标快测比较。"""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from crossover import SEEDS
from flat_pairs import indexed
from split_path import CUTS, read
from verify import require, table

LENGTHS = (128, 2048)
TRAIN, TEST = (77, 79), (78, 80)
FIELDS = ('run probe sender cut seed length span_us w1_us w2_us acquire_us recv_us post_us '
          'max_local_us early_ready_us tail_ready_us source_us vec_join_us compute_us publish_us '
          'send_tail_us first_poll_us later_poll_us pending_us')
PRED = 'cut length old_us base_us diagnostic_us max_local_us beta scaled_us'
COMP = 'sender cut length mean_us p95_us old_error_us base_error_us diagnostic_error_us scaled_error_us'


def verify(rows):
    keyed = {}
    for r in rows:
        n, seed, p, length = (r[k] for k in ('run', 'seed', 'probe', 'length'))
        require(seed in SEEDS and n == 2913+SEEDS.index(seed), "诊断种子")
        require(p in range(2905, 2913) and length in LENGTHS, "诊断编号和长度")
        cut = 4*(p-2905) if p <= 2910 else 12
        sender = {2911: 1, 2912: 36}.get(p, 42)
        key = (sender, cut, seed, length)
        require((sender, cut) == (r['sender'], r['cut']) and key not in keyed, "诊断重复或分工不符")
        require(all(isfinite(t) and t >= 0 for t in r.values()), "诊断数值")
        parts = ('w1', 'w2', 'acquire', 'recv', 'post')
        require(abs(sum(r[k+'_us'] for k in parts) - r['span_us']) < .000004, "阶段不闭合")
        require(0 < r['span_us'] <= r['max_local_us'] and r['early_ready_us'] <= r['vec_join_us'],
                "分段边界")
        keyed[key] = r
    require(len(keyed) == 64, "诊断覆盖")
    return keyed


def gain(data, seeds, length, i, starts, col=0):
    rows = [mean(frame[k+3][col]-frame[k+i][col] for k in starts)
            for (s, _, l), frame in data.items() if s in seeds and l == length]
    require(len(rows) == 2*len(seeds), "缺少同帧对照")
    return mean(rows)


def slope(pairs):
    require(pairs and all(isfinite(t) for xy in pairs for t in xy), "拟合输入")
    norm = sum(a*a for a, b in pairs)
    require(norm > 0, "无可辨识变化")
    return max(0., sum(a*b for a, b in pairs) / norm)


def predict(root):
    observed = verify(table(root, 'transition-2916.csv', FIELDS))
    prior = indexed(root, 2788)
    frozen = read(root)

    def delta(seeds, l, cut, field='span_us'):
        return mean(observed[42, 12, s, l][field]-observed[42, cut, s, l][field] for s in seeds)

    training = [(delta(TRAIN, l, cut), gain(prior, TRAIN, l, i, (2776, 2782)))
                for l in LENGTHS for i, cut in enumerate(CUTS) if cut != 12]
    beta = slope(training)
    for i, cut in enumerate(CUTS):
        for l in LENGTHS:
            raw = delta(TEST, l, cut)
            old = frozen[f'round_{cut}', 'test', l, 1.5, 0][1]
            # 同种子 R2525 的无时标实测作为简单迁移基准，不参与拟合。
            base = gain(prior, TEST, l, i, (2776, 2782))
            yield cut, l, old, base, raw, delta(TEST, l, cut, 'max_local_us'), beta, raw*beta


def output(rows):
    for r in rows:
        yield [round(x, 6) if isinstance(x, float) else x for x in r]


def compare(root):
    rows = table(root, 'forecast-2916.csv', PRED)
    require([list(r.values()) for r in rows] == list(output(predict(root))), "已冻结预测发生变化")
    data = indexed(root, 2929)
    for s, k in ((42, 2917), (36, 2923)):
        for r in rows:
            i, l = CUTS.index(r['cut']), r['length']
            obs, tail = [gain(data, TEST, l, i, (k,), j) for j in (0, 1)]
            yield (s, CUTS[i], l, obs, tail, *(r[field+'_us']-obs for field in
                                              ('old', 'base', 'diagnostic', 'scaled')))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    writer = csv.writer(sys.stdout, lineterminator='\n')
    verify_mode = sys.argv[1:] == ['--compare']
    require(not sys.argv[1:] or verify_mode, "未知参数")
    writer.writerow((COMP if verify_mode else PRED).split())
    writer.writerows(output(compare(root) if verify_mode else predict(root)))
