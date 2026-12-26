# TP8 分片的跨层复用

八卡可选组 `fast-qb-wo-reuse-dq` 以 `fast-qb-wo-add-dq` 为基础，保留原生 TP8 通信、原生拒绝采样与 W2 补零。目标形状为 BS=1、DSpark K=5、W4A8 每通道、路由专家 TP8、W2 物理 K=320。真实八卡命令见[验证指南](agent-bench8.md#tp8-复用测试)。

## A3 上的完整引擎复测

Ascend910_9382，vLLM-Ascend 0.35，1214 配置。使用独立的 40 层主干与 3 层草稿 dummy 权重、缩小的 Engram 词表和主机卸载。仅启用一或两个物理分片，双分片含 88 次两路归约。每个输入长度取种子 77 至 79，温度 1，逐请求产生 512 个 token。合并 rank 0 相邻 T6K5 引擎入口间隔，每次请求去掉首尾各三步。均值与 P95 单位为毫秒。

| 物理分片 | 输入 | 稳态步数 | 均值 | P95 | 4661 / 均值，tok/s |
|---:|---:|---:|---:|---:|---:|
| [1](../probes/engine8/reuse/cleanR1.jsonl) | 128 | 253 | 10.870 | 11.519 | 428.8 |
| 1 | 2048 | 254 | 12.027 | 12.196 | 387.5 |
| [2](../probes/engine8/reuse/cleanR2.jsonl) | 128 | 247 | 11.926 | 12.585 | 390.8 |
| 2 | 2048 | 252 | 12.975 | 13.160 | 359.2 |

与[上一组独立重编的双分片数据](../probes/engine8/tpaddrepeat2.jsonl) 12.437 / 14.081 ms 相比，两档分别减少 0.511 / 1.106 ms。每种分片数下的 7 组输出摘要与 6 组拒绝采样计数都与相应的原生组和 add 组相同。不同进程、不同权重分片数的运行会有波动。折算使用固定 4.661，不能用来报告真实八卡输出速度或模型精度。

计时之后独立采集的双分片设备轨迹显示，短、长输入主干路由加共享专家阶段分别为 3.872 / 3.900 ms，mHC 与相邻投影 1.857 / 1.844 ms，注意力内核阶段 0.434 / 0.783 ms。两段主干归约合计 0.715 / 0.705 ms。这些是相邻阶段起点之差，包括可见间隔。轨迹与请求均值来自不同运行，不能直接相加。

## 五项改动与逐值验证

1. [主干 W1](tp8-nz-resident.md)使用模式 12，在 L0A 复用同一个 token 的两个 INT4 分量，保留原始 NZ 权重和尺度。T5 草稿沿用原路径。
2. [草稿采样](tp8-t6-draft-probe.md)把 Markov 偏置并入五步 Triton 采样，保持原始舍入与随机数语义。
3. [C2 元数据](../runner/c2meta910.py)由每个 token 一个 Triton 程序生成，首个程序同时写入环形元数据、完成掩码和源位置。只替换 0.35 的单请求压缩状态任务。若不匹配则沿用原任务，未命中目标形状的测试不通过。用安装包原函数对照 5 种组合，每种 12 次直接执行、96 次图回放。T6 和 RoPE 同时启用时，[独立微测](../probes/engine8/reuse/c2.jsonl)中位数由 234.73 降到 4.66 µs。实际引擎可能重叠这部分工作。
4. [mHC 和 Q_A/KV](../probes/w4a8/rollgen.py)用每个 Cube 的完成通知唤醒一对 Vector 核，分上下两段反量化。模式 7 提前读取一块权重，保留原 mHC 投影与舍入次序。对照 9 个中间量和输出，含 INT32 投影结果。独立计时按 T6 的 39 份、T5 的 3 份权重分别测试。T6 两轮均值由 0.981 / 0.982 降到 0.912 / 0.912 ms，160 对中 159 对更快。完整图合计命中 39 次，不能把两种形状的微测合计当作完整图。
5. [稀疏注意力](../runner/paged910.py)在同一次 T6 图捕获的相邻层复用已选长程 KV。每个源层在图内重新生成选中数据，索引和缓存写入层、流、页表、可见长度、张量地址或形状变化均会中断复用。每层独立计算查询、滑窗与注意力。长输入每步由 38 次收集降至 8 次，其余 30 层直接读取。两种压缩比例和三种容量下，交替使用两组查询、滑窗和偏置，合计 68,419,584 个 BF16 输出与原生实现逐值一致。

## 复现

按[分片实验指南](shard-engine.md#复跑与复核)准备模型与环境。在项目根目录构建。示例只选择一个逻辑设备，测试双分片时把 `DIES` 改为两个可用设备。

```bash
source env/base.sh
source moe/vendor.sh
export PYTHONPATH="$PWD/runner:$PWD/deploy/ascend:$PWD:${PYTHONPATH:-}"
bash deploy/ascend/inside.sh build 1 1 1 0 1 1 1 1 1
export ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=1
python3 probes/engine8/check_c2.py
python3 probes/engine8/check_paged.py --sparse --rotate --reuse
(
  cd probes/w4a8
  export TASK_QUEUE_ENABLE=0
  COUNT=64 SEED=6391 python3 check_roll_piece.py
  COUNT=96 SEED=17354 MODES=7,6,5,4 python3 check_roll_piece.py
)
DIES=0 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-reuse-dq --reject
python3 probes/engine8/verify_reuse.py
```

最后一条命令在 CPU 上复算仓库中的[留档结果](../probes/engine8/reuse)。它检查路由权重形状与独立分配、草稿五步覆盖、跨层共享次数、输出、拒绝计数和每步设备调用，保留跨机器的性能差异。
