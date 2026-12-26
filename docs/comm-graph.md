# 88 次归约与完整请求的差距

在单机 910_9382 的两个逻辑设备上，使用 CANN 9.3、vLLM-Ascend 0.35，通信缓冲区配置 256。默认组未设置 `HCCL_OP_EXPANSION_MODE`，另一个组显式设为 `AIV`。本机两组均未设置 `HCCL_DETERMINISTIC`。每次启动新进程，不在同一个通信域中切换。八路步骤见[操作指南](agent-bench8.md#无权重八路通信对照)。不同型号、版本或拓扑的默认值和支持范围需在目标机核实。

## 脱离模型的测试

81 次 6×5120、7 次 5×5120 的 BF16 SUM。每组 64 次计时，每次取最慢 rank。另做计算对照，在每次归约前执行两次单位矩阵投影，每个投影宽度 5120。总计 176 个投影，保证有计算间隔且容易检验结果。单位为 ms。[四组原始记录](../probes/engine8/comm/graph.json)。

| 顺序 | 连续归约 | 仅计算 | 穿插计算与归约 | 组合减计算 |
|---|---:|---:|---:|---:|
| 默认 | 7.105 | 4.090 | 7.118 | 3.028 |
| AIV | 0.528 | 4.132 | 4.636 | 0.505 |
| AIV | 0.528 | 4.091 | 4.614 | 0.524 |
| 默认 | 7.264 | 4.132 | 7.253 | 3.121 |

三张图均使用可精确表示的整数验证五次。连续归约图另用固定随机 BF16 输入重放六次，四组中的两个 rank 输出摘要全部相同。双路只有两个加数，无法由此保证八路求和顺序或生成结果一致。

## 真实引擎调度与裁剪权重

同一组 `fast-qb-wo-core-dq`，自动选中 24 块。40+3 层 TP8 尺寸的独立 dummy 权重、两物理分片、DSpark K=5、拒绝采样。各自 7 次输出摘要及 6 组拒绝计数均与对应原生组一致。每次启动包括独立的计时与额外 Level0 采样。下面两种归约指标覆盖范围不同，不相加。

| 形状 | 展开设置 | step 均值 / P95 ms | 固定 4.661 tok/s | 88 次归约累计 ms | 主干两段归约区间 ms |
|---|---|---|---:|---:|---:|
| 128 | [默认](../probes/engine8/comm/commDef.jsonl) | 12.932 / 13.575 | 360.4 | 1.483 | 1.507 |
| 128 | [AIV](../probes/engine8/comm/commAiv.jsonl) | 12.014 / 12.670 | 388.0 | 0.631 | 0.726 |
| 2048 | 默认 | 14.039 / 14.305 | 332.0 | 1.437 | 1.468 |
| 2048 | AIV | 13.117 / 13.298 | 355.3 | 0.657 | 0.753 |

整步仅减少约 0.92 ms。连续归约会使调度成为瓶颈，实际引擎里通信调度与计算可以重叠。分析器保留 `allreduceAicpuKernel` 和 `allgatherAicpuKernel` 的调用总量。只有在每一周期可找到对应 HCCL 区间的情况下，才在按顺序划分阶段时移除异步记录。保留原时间戳和周期边界。所有数值均来自本机双路，八卡结果需要重新测量。

在匹配的环境中可使用下列命令。组装与模型准备见[分片引擎](shard-engine.md)和[专家分块](core-grid.md)。

```bash
source env/base.sh
ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_BUFFSIZE=256 python3 deploy/ascend/comm910.py --world 2
for mode in default aiv; do
  DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh \
    --profile fast-qb-wo-core-dq --reject --hccl-mode "$mode"
done
python3 probes/engine8/verify_comm.py
```

最后一条命令在 CPU 上复算已归档数据。


## 归约精度对照

用同一组 BF16 部分和，比较直接 BF16 SUM、转 FP32 后 SUM、AllGather 后按 rank 递增顺序用 FP32 累加。最后两种方法只在输出时舍入到 BF16。[固定顺序内核](../runner/ranksum910.py)每个程序处理连续 1024 个元素，归约占用 25 或 30 个程序。AllGather 按 rank 数增加暂存量，八路 T6 的局部暂存约 480 KiB。两路结果无法代替八路网络测量。

在相同双 DIE 环境运行 `python3 deploy/ascend/comm910.py --world 2 --compare precision`，需将 `runner` 加入 `PYTHONPATH`。测试请求 AIV，不断言每个算子都选用相同的通信内核。每个进程组执行一个方向，分别为 ABC 和 CBA。表内均值取自[两次记录](../probes/engine8/comm/precision.json)，单位为 ms。P95 一列是每次的 P95 再取平均。

| 88 次通信与本地转换 | 连续通信 | P95 | 穿插计算后的增量 | 两轮所有输出相同 |
|---|---:|---:|---:|---|
| A · BF16 SUM | 0.529 | 0.532 | 0.508 | 是 |
| B · FP32 SUM | 1.130 | 1.133 | 1.109 | 是 |
| C · BF16 AllGather 与本地 FP32 求和 | 0.795 | 0.798 | 0.822 | 是 |

每个方法使用同一组整数先逐值检查，再额外用固定随机 BF16 输入分别在连续图和穿插单位投影的图中各复测 6 次。`consistent_across_passes` 在反馈中表示同一方法、所有 rank、重放、图形和两轮结果的摘要全部相等。`fp_ref_mismatches` 和 `spaced_fp_ref_mismatches` 是两种图各自相对于 CPU 逐 rank FP32 加法再转 BF16 的逐元素不等数，取该轮所有 rank 和重放的最大值。两个加数时三种方法都得到零差异。多加数时 FP32 也有舍入顺序的影响。判断加速前仍须复核真实八路输出和精度。


## 双路裁剪引擎内的归约替换

同一 0.35 openEuler 构建，两个 A3 DIE，逻辑 EP8 的两份分片。40+3 层独立 dummy 权重，`fast-qb-wo-tail-ep`，W4 网格 20，Engram 主机卸载，AIV，拒绝采样。每组预热后两个输入长度各测 3 次，每次生成 512 token。下表是每步均值和 P95，单位为 ms。默认对照本身已启用模型算子优化，只隔离归约的变化。

| 归约方法 | L128 均值 / P95 | L2048 均值 / P95 |
|---|---:|---:|
| [原生 BF16 SUM](../probes/engine8/comm/stepPlainEp20a.jsonl) | 11.321 / 12.573 | 12.464 / 13.397 |
| [FP32 SUM](../probes/engine8/comm/stepFloatEp20a.jsonl) | 12.172 / 13.721 | 13.297 / 14.244 |
| [AllGather 后固定顺序求和](../probes/engine8/comm/stepGatherEp20a.jsonl) | 11.585 / 13.168 | 12.796 / 13.933 |
| [固定顺序求和复测](../probes/engine8/comm/stepGatherTraceEp.jsonl) | 11.696 / 13.031 | 12.792 / 13.673 |

四组的预热和六次生成输出摘要、接受计数一致。固定顺序求和比同构建双路原生多用 0.26–0.38 ms。双路只有两个加数，这个实验的用途是确认调用覆盖并估算额外成本。八路需实测稳定性与吞吐。

复测在计时之后额外采集两个 rank 的算子时间线。每个周期内有 92 次 AllGather，其中 88 次紧跟本地求和。只对这 88 对做归约边界对齐，得到跨 rank 平均归约区间合计 1.526 / 1.466 ms，包含等待较晚分片的时间。核验命令为 `python3 probes/engine8/verify_comm.py`。复现时参照[裁剪引擎](shard-engine.md)，双路命令选用 `--profile fast-qb-wo-tail-ep --reject --kernel-cores 20 --hccl-mode aiv`，分别追加 `--sum-method native`、`--sum-method fp32`、`--sum-method gather`。
