"""汇总单路合成算子原始记录。损失一行也要拒绝，不能据此给出 TP8 速度。"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from qli_probe import cases
from qli_plan import CHUNKS, TP, require, gathered_bytes


def collect(rows, suite, n, c2_only=False):
    expected = [case for case in cases(suite, n) if not c2_only or case[2] == 2]
    require(len(rows) == len(expected), '样本缺失或重复')
    require(len({r['seed'] for r in rows}) == len({r['rounds'] for r in rows}) == 1, '混用种子或轮数')
    require(rows[0]['rounds'] in (0,4,8), '轮数不支持')
    for row, key in zip(rows, expected):
        require(tuple(row[k] for k in ('end','rows','ratio','style')) == key, '样本配置或顺序不同')
        require(row['receive_per_rank'] == gathered_bytes(n, row['ratio']), '逻辑接收量不匹配')
        ok = {}
        for tag, widths in (('raw', (512,2048,1) if key[2]==1 else (512,)),
                            ('ordered',(512,1)), ('post',(512,1))):
            pairs = row[tag+'_diff']
            require(len(pairs) == len(widths), '比对项缺失')
            for (changes, count), width in zip(pairs, widths):
                require(type(changes) is int and type(count) is int and 0 <= count <= n
                        and count <= changes <= width*count, '差异数或行数非法')
            ok[tag] = not any(changes for changes, _ in pairs)
        for tag, matched, size in [('qli', ok['raw'] and ok['ordered'], TP+1), ('post', ok['post'], 2)]:
            times = row[tag+'_us']
            require(row[tag+'_exact'] is matched, '差异与结果标志矛盾')
            require(len(times) == (size if matched and row['rounds'] else 0)
                    and all(math.isfinite(t) and t > 0 for t in times), '计时样本缺失或异常')
    result = []
    for a, b in zip(rows[::2], rows[1::2]):
        fields = [a[k] for k in ('end', 'rows', 'ratio', 'seed', 'rounds')]
        for tag in ('qli','post'):
            matched = all(r[tag+'_exact'] for r in (a,b))
            delta = None
            if matched and a['rounds']:
                # 每种输入分别取整批中位数与最慢局部片中位数之差，再保留较小值。
                delta = round(min(r[tag+'_us'][0] - max(r[tag+'_us'][1:]) for r in (a,b)),3)
            fields.extend([int(matched), delta])
        fields.append(a['receive_per_rank'])
        result.append(fields)
    return result


def differences(rows):
    yield ('end rows ratio style raw_id_rows raw_block_rows raw_length_rows ordered_rows '
           'ordered_length_rows split_post_rows split_length_rows').split()
    for row in rows:
        raw = [v for _, v in row['raw_diff']]
        yield [row[k] for k in ('end', 'rows', 'ratio', 'style')] + raw + [''] * (3 - len(raw)) + [
            v for _, v in row['ordered_diff'] + row['post_diff']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='只含 qli_probe.py 标准输出的 JSON 行')
    parser.add_argument('--suite', choices=['quick', 'long'], default='quick')
    parser.add_argument('--rows', type=int, choices=CHUNKS, default=2048)
    parser.add_argument('--c2-only', action='store_true')
    parser.add_argument('--differences', action='store_true', help='输出逐例差异行数，仍以非零退出码报告不匹配')
    args = parser.parse_args()
    rows = list(map(json.loads, args.path.read_text().splitlines()))
    output = collect(rows, args.suite, args.rows, args.c2_only)
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.differences:
        out.writerows(differences(rows))
    else:
        out.writerow(['end','rows','ratio','seed','rounds','qli_exact','qli_local_margin_us',
                      'post_exact','post_local_saving_us','logical_receive_B'])
        out.writerows(output)
    if any(not (v[5] and v[7]) for v in output):
        raise SystemExit(1)
