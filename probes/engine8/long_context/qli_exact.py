"""单设备重放整批和八个局部片。默认只复核脱敏数据，--run 需要原生 QLI 环境。"""
import argparse
import csv
import math
from pathlib import Path
import sys

from qli_layout import convert
from qli_plan import require, split
from qli_probe import diff, launch, make_inputs, measure, post_call, validate

ENDS = (8192, 16385, 131072, 524287, 524288, 2048, 4096, 14336, 32768, 65536,
        129024, 262144, 393216, 522240)
TIMED = {8192, 16385, 131072, 524287, 524288, 262144}
STYLES = ('random', 'repeated')
COLUMNS = ('end style seed rounds raw_diff_rows ordered_diff_rows lengths_diff_rows full_us'.split()
           + [f'slice_{i}_us' for i in range(8)])


def plans(torch, end):
    """使用与原始整批相同的右下因果关系。两路均在计时前准备调度。"""
    full, = split(end - 2048, 2048, 2, ranks=1)
    parts = split(end - 2048, 2048, 2)

    def vector(*items):
        return torch.tensor(items, dtype=torch.int32, device='npu')

    source = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        32, 1, 128, 512, 2, batch_size=1, max_seqlen_k=full.keys,
        cu_seqlens_q=vector(0, 2048), seqused_k=vector(full.keys), cmp_residual_k=vector(full.residual),
        max_seqlen_q=2048, layout_q='TND', layout_k='PA_BBND', mask_mode=3, cmp_ratio=2)
    require(source.dtype == torch.int32 and source.numel() == 1024, '原生布局变更')
    native = source.flatten()[:864].cpu().tolist() + [0] * 160
    schedules = convert(native, end)
    return full, parts, source, [vector(*words).view_as(source) for words in schedules]


def case(torch, prepare, end, style, config):
    data, positions = make_inputs(torch, end, 2048, 2, style, 1017, 'npu:0')
    full, parts, source, schedules = config
    reference = launch(torch, data, full, schedule=source)
    calls = [launch(torch, data, part, schedule=s) for part, s in zip(parts, schedules, strict=True)]
    raw, = reference()

    def order(ids):
        return post_call(torch, prepare, ids, positions, 2, [(0, 2048)])()

    expected = order(raw)
    validate(torch, (raw,), expected, positions, 2)

    def check():
        merged = torch.cat([call()[0] for call in calls], dim=0)
        return diff(torch, (raw,), (merged,)) + diff(torch, expected, order(merged))

    errors = [n for _, n in check()]
    rounds = 4 if end in TIMED else 0
    times = [''] * 9
    if rounds and not any(errors):
        times = measure(torch, [reference, *calls], rounds)
        require(not any(n for _, n in check()) and torch.equal(reference()[0], raw), '重复调用不一致')
    return [end, style, 1017, rounds, *errors, *times]


def replay(out):
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
    require(torch.npu.device_count() == 1, '需要独占的一路可见设备')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(2)
    enable_custom_op()
    init_device_properties_triton()
    with torch.inference_mode():
        out.writerow(COLUMNS)
        for end in ENDS:
            config = plans(torch, end)
            for style in STYLES:
                x = case(torch, prepare_indexer_indices, end, style, config)
                out.writerow(x)
                require(not any(x[4:7]), '索引或长度变化，拒绝计时')


def summary(records):
    expected = [(n, s) for n in ENDS for s in STYLES]
    rows = list(records)
    require([(int(x['end']), x['style']) for x in rows] == expected, '用例不完整或重复')
    for row in rows:
        end = int(row['end'])
        require(list(row) == COLUMNS and int(row['seed']) == 1017, '列或种子不符')
        require(all(int(row[k]) == 0 for k in COLUMNS[4:7]), '存在差异')
        times = [row[k] for k in COLUMNS[7:]]
        if end not in TIMED:
            require(not any(times) and int(row['rounds']) == 0, '额外计时')
            continue
        require(int(row['rounds']) == 4 and all(0 < float(x) < math.inf for x in times), '计时缺失')
        whole, *local = map(float, times)
        worst = max(local)
        yield [end, row['style'], whole, worst, round(whole / worst, 4), round(whole - worst, 3)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if args.run:
        replay(writer)
    else:
        with Path(__file__).with_suffix('.csv').open() as f:
            checked = list(summary(csv.DictReader(f)))
        writer.writerow('end style full_us slowest_slice_us compute_ratio margin_us'.split())
        writer.writerows(checked)
