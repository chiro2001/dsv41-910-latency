"""用脱敏计数复核两处 Engram 门控的独立回放。每行对应一个六位置输入。"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = 'layer sample native_copy native_probe resident_copy output rotation h2 k2 product inv_h inv_k dot gate'.split()
STAGES = FIELDS[6:]
ELEMENTS = 6 * 4 * 5120
BRANCHES = 6 * 4


def require(valid, why):
    if not valid:
        raise ValueError(why)


def load():
    with (HERE / 'gate_replay.csv').open(encoding='utf-8', newline='') as src:
        data = csv.DictReader(src)
        require(data.fieldnames == FIELDS, '表头与版本不一致')
        return list(data)


def summarize(rows):
    sums = {key: 0 for key in FIELDS[5:]}
    seen = set()
    for row in rows:
        require(set(row) == set(FIELDS), '字段不完整')
        require(all(isinstance(v, str) and v.isascii() and v.isdecimal()
                    for v in row.values()), '计数必须是非负整数')
        counts = {k: int(v) for k, v in row.items()}
        key = counts['layer'], counts['sample']
        require(key not in seen, '重复输入')
        seen.add(key)
        require(all(counts[k] == 0 for k in FIELDS[2:5]), '快照回放或插桩一致性未通过')
        for k in sums:
            bound = ELEMENTS if k in ('rotation', 'output') else BRANCHES
            require(counts[k] <= bound, '超出检查范围')
            sums[k] += counts[k]
        # 相同 BF16 残差、值向量及逐元素算术。系数仅影响自己的 5120 个通道。
        require(counts['output'] <= counts['gate'] * 5120, '输出差异超出系数能影响的范围')
    require(seen == {(j, i) for j in (1, 14) for i in range(7)}, '缺少输入或门控层错误')
    require(sums['rotation'] == 0, '先检查反向旋转')
    return sums


if __name__ == '__main__':
    result = summarize(load())
    print('对照组数、分支数、输出元素数', 14, 14 * BRANCHES, 14 * ELEMENTS)
    print('各检查点的差异数', result)
