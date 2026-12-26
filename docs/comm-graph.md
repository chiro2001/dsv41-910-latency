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
