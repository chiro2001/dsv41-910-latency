"""复核 128K 单请求，分开计算输入、缓存、后段出口和整请求的通过条件。"""
import csv
from pathlib import Path
import sys

HEADER = ('run case copies ffn_segments c1_segments first_block_checks full_tiles sparse_segments '
          'smla_words smla_differences norm_diff latent_diff first_tile last_tile replay_inputs '
          'replay_outputs native_drafts native_accepted pair_drafts pair_accepted first_output '
          'first_burst counts_equal physical_checked physical_equal physical_reads_equal rewrite_planes').split()


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def validate(raw):
    if list(raw) != HEADER:
        raise ValueError('列数或顺序变化')
    r = {k: int(v) for k, v in raw.items()}
    if (r['copies'], r['first_block_checks'], r['full_tiles'], r['sparse_segments']) != (8, 419, 6144, 64):
        raise ValueError('前段覆盖不足')
    if r['ffn_segments'] not in (1, 2) or r['c1_segments'] not in (1, 2) or r['case'] != 2 + 2*r['ffn_segments']:
        raise ValueError('分段条件变化')
    if not (0 <= r['smla_words'] <= 8*64*1024 and r['smla_differences'] == r['norm_diff'] == 0):
        raise ValueError('稀疏对照或输入不一致')
    size = r['latent_diff']
    a, b = r['first_tile'], r['last_tile']
    if size == 0:
        if (a, b) != (-1, -1):
            raise ValueError('无差异却有首末坐标')
    elif not (a % 128 == b % 128 == 0 and 0 <= a <= b < 131072 and
              0 < size <= 1 + (b-a)//128 and (size > 1 or a == b)):
        raise ValueError('分段数或区间无效')
    if not (0 <= r['replay_inputs'] <= 19*16 and 0 <= r['replay_outputs'] <= 20*16):
        raise ValueError('后段超出范围')
    for prefix in ('native', 'pair'):
        if not 0 <= r[prefix+'_accepted'] <= 5*r[prefix+'_drafts'] or r[prefix+'_drafts'] < 1:
            raise ValueError('投机计数无效')
    same = (r['native_drafts'], r['native_accepted']) == (r['pair_drafts'], r['pair_accepted'])
    if (r['counts_equal'] != int(same) or not -1 <= r['first_output'] < 256 or
            not -1 <= r['first_burst'] <= 256):
        raise ValueError('请求计数或首差不符')
    checked = r['physical_checked']
    if not (0 <= r['physical_equal'] <= r['physical_reads_equal'] <= checked <= 1 and
            (0 <= r['rewrite_planes'] <= 4 if checked else r['rewrite_planes'] == -1)):
        raise ValueError('缓存观察与判定矛盾')
    return r


def summary(rows):
    seen = set()
    control = None
    for raw in rows:
        r = validate(raw)
        key = r['c1_segments'], r['ffn_segments']
        pair = r['native_drafts'], r['native_accepted']
        if control is None:
            control = pair
        if key in seen or pair != control:
            raise ValueError('重复候选或原生计数变化')
        seen.add(key)
        request = r['counts_equal'] and r['first_output'] == r['first_burst'] == -1
        tail = r['replay_inputs'] == r['replay_outputs'] == 0
        stable = int(not r['rewrite_planes']) if r['physical_checked'] else -1
        yield [r['run'], r['case'], *key, r['latent_diff'], int(tail), int(request), stable,
               int(request and tail and not r['latent_diff'] and r['physical_equal'])]
    if seen != {(1, 1), (1, 2), (2, 1), (2, 2)}:
        raise ValueError('缺少分段对照')


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('run case c1_segments ffn_segments latent_diff tail_exact request_exact unchanged_on_rewrite cross_shape_exact'.split())
    out.writerows(summary(load()))
