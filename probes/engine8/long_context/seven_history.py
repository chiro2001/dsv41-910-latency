"""对齐第 20 层的两个写入时刻、末段读取和七行图的出口检查。"""
import csv
from pathlib import Path
import sys

import seven_checks

COLUMNS = ('run case phase copies first_frame last_frame full_rows full_elements hidden_rows mix_rows '
           'decode_changes staging_changes exit_changes index_first full_index full_long full_scale '
           'replay_index replay_long replay_scale terminal_changed selected selected_changed hits '
           'local_long readback').split()
RESULT = ('run frames changed_frames prefill_rows exit_changes selected_changed terminal_changed '
          'different_before_graph accessed_changed_history').split()


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def compare(rows, proofs):
    groups = {}
    for raw in rows:
        need(list(raw) == COLUMNS, '观测字段变化')
        r = {k: int(v) for k, v in raw.items() if k != 'phase'}
        need(r['copies'] == 8 and min(r.values()) >= 0, '缺少副本或出现负数')
        cases = groups.setdefault(r['run'], [])
        need(len(cases) < 3 and raw['phase'] == ('observe', 'reference', 'joint')[len(cases)]
             and r['case'] == 11+len(cases), '顺序错误')
        need(0 <= r['selected_changed'] <= r['selected'] <= 64 and r['hits'] <= 128
             and bool(r['hits']) == bool(r['selected']) and r['local_long'] <= 64
             and r['terminal_changed'] <= 128 and r['readback'] == 0, '末帧或缓存回读异常')
        cases.append(r)
    proof_rows = list(proofs)
    summary = {(s[0], s[1]): s for s in seven_checks.summary(proof_rows)}
    by_case = {(int(x['run']), int(x['case'])): x for x in proof_rows}
    need(groups, '缺少观测')
    for run, cases in groups.items():
        need(len(cases) == 3 and (run, 13) in summary, '未关联五出口')
        observed, reference, candidate = cases
        ledger = summary[run, 13]
        receipt = by_case[run, 13]
        need((receipt['ref'], receipt['batch'], receipt['input']) == ('12', '2', '131072')
             and ledger[2] == 64 and ledger[4] == candidate['exit_changes'], '出口与帧数矛盾')
        for r in (observed, reference):
            need(not any(r[k] for k in COLUMNS[4:21]) and not r['selected_changed'],
                 '重复原生已有变化')
        need(all(observed[k] == reference[k] for k in ('selected', 'hits', 'local_long')),
             '原生自身重写或访问不同')
        r = candidate
        start, end = r['first_frame'], r['last_frame']
        need(1 <= start <= end <= 64 and r['index_first'] == start and
             ledger[5:9] == [start, 0, 7, 0], '首差不对应')
        frames = end-start+1
        need(r['full_rows'] == frames*2042 and r['full_rows'] <= r['full_elements'] <= 4*r['full_rows']
             and r['mix_rows'] == r['hidden_rows'] == frames and not r['staging_changes']
             and not r['decode_changes'], '输入变化或行数不符合本次复现')
        for plane in ('full_', 'replay_'):
            need(r[plane+'index'] == r[plane+'long'] == frames and r[plane+'scale'] <= frames,
                 '缓存写入计数不符')
        need(r['selected_changed'] <= r['replay_long'], '变化的历史位置数量不足')
        yield [run, 64, frames, r['full_rows'], r['exit_changes'], r['selected_changed'],
               r['terminal_changed'], int(r['full_elements'] > 0), int(r['selected_changed'] > 0)]


if __name__ == '__main__':
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(RESULT)
    w.writerows(compare(load(), seven_checks.load()))
