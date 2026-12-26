# 950DT 的 3.641 ms 从哪里来

[linfeng-yuan 的 PR #27451](https://github.com/vllm-project/vllm-ascend/pull/27451) 给出的单流基准用 8×950DT、DSpark K=5，温度 1.0，4 种请求各跑 5 个种子，流式输出 4096 token。平均每轮产出 4.661 个 token，平均 step 3.641 ms，decode 1281.95 tok/s，含预填充 1172 tok/s。单次最快 3.496 ms。PR 没给出同一批请求关闭优化后的完整基线，因此不估计每项优化各自的提速倍数。

4.661 是每轮产出长度，包含主模型的一个 token。它提高 TPS，不能把 26 ms 的一次前向缩短到 4 ms。按各请求分项平均和先平均时延再相除有少量差异。

## 按同一组边界比较

[Yuan 的 AOT 报告](https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/docs/ASCENDC_AOT.md#L283-L300)另有一次八卡服务实测，平均 step 3.5297 ms、产出 4.650501 token、1319.72 token/s。其独立设备采样的典型窗口为 49 条记录。下表沿用[多层分组](https://github.com/linfeng-yuan/vllm-ascend/blob/bfbb08575e75e717da179ca889144da49bbbb918/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py#L430-L535)，先对每个位置取设备耗时中位数，再相加。没有把间隙计入，不能用合计替代平均 step。PR 的 89 条、3.641 ms 与 AOT 的 49 条、3.5297 ms 属于不同测试。

| 设备记录范围 | A3 EP8 ms | A3 TP8 ms | Yuan AOT ms | TP8 减 Yuan ms |
|---|---:|---:|---:|---:|
| Track F，8 个主干组及草稿三层 | 8.50914 | 8.24479 | 2.90932 | +5.33547 |
| 两次 MIX，含词表投影 | 0.40799 | 0.41355 | 0.09735 | +0.31620 |
| 其余计算及采样 | 2.64025 | 2.71177 | 0.58793 | +2.12384 |
| 合计 | 11.55739 | 11.37011 | 3.59460 | +7.77551 |

A3 采用[双 DIE 原生拒绝采样](shard-engine.md#逆旋转和共享专家加法融合)的两项融合版，L128 的独立短请求。约 69% 的 TP8 设备时差在 Track F 内。[统计边界](../deploy/ascend/stages910.py)覆盖主干第 2 至 39 层的分组计算和三层草稿，层号从 0 开始。主干第 0、1 层和两处 Engram 区间均在组外。A3 纯 TP8 的该组中，主干专家及共享分支 3.643 ms，mHC 与合并进去的投影 1.902 ms，注意力与输出投影 1.137 ms，两类归约核 0.434 ms，其余 QKV 和路由 0.616 ms，草稿三层 0.514 ms。归约等待可能还落在其他核和空隙中。

这 38 层的路由上投影 1.582 ms，下投影 0.887 ms，合计 2.470 ms。可用 [verify.py](../probes/engine8/verify.py) 复算。按每个槽位各读一次 INT4 计算，每个 rank 的 38 层权重字节数为 `38 × 36 × 5120 × (576 + 320) / 2`，约 3.14 GB。覆盖全部 40 层则是 3.30 GB，对应两次投影逐位置中位数之和 2.601 ms。这里按 W2 补齐后的 K=320 计，不含尺度和激活，未扣除重复命中与缓存复用，实际 HBM 流量还需要硬件计数器。把多个算子合并为一次启动可以省去部分中间读写与调度，投影权重本身仍要读。两端设备、权重格式、采样负载及物理卡数也不同，无法直接从此表单独算出 SuperKernel 的收益。

## 代码实现与 A3 对应项

下表按 [2fc94e5 版本的 specialized decoder](https://github.com/linfeng-yuan/vllm-ascend/tree/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency) 核对。PR 报告每步 89 个 kernel。内核仓库另有一组 3.5297 ms 的 AOT 服务测试，使用不同的后端快照。两组数据及原始 DSL 的移植分析见 [SuperKernel 笔记](yuan-superkernel-910.md)。

| 部分 | 950DT 路径 | 本次 A3 实现和差距 |
|---|---|---|
| 部署 | 入口检查 950DT、纯 TP8、单请求、FULL 图，以及外部 `ascend-dsv41-kernels` ABI 1.0 | 910_9382 单卡两 DIE，HCCL TP2，使用进程内插件。仅修改检查条件无法补齐内核 |
| MoE | [moe.py](https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/moe.py#L97-L132) 要求 deepseek_v4_fp8、专家 FP4、32×32 分块。2304/8=288 个逻辑通道，打包到 320 个物理通道 | 每 rank 1152 通道，W4A8 先拆解 INT8 激活，以两个 INT4 行计算再合并。层内各专家独立，路由和量化有独立开销 |
| 执行 | [fused_layer.py](https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py#L396-L480) 按可融合的连续层构建多层描述符，把注意力、mHC、MoE 和通信交给 Track F。短图可将 L20 至 L39 合为一组 | 实现了层内 mHC、QKV、KV 写入、INT4 矩阵乘、共享专家错峰、Wo_B 原位归约。多层仍逐层启动，当前时间线约 1725 条记录，含 HCCL 主子任务，无法与 PR 的 kernel 数直接相除 |
| 索引和状态 | 长短 ACL 图、元数据重放、索引发布与复用，Engram 查表和投影重叠 | 有 512、1025、8192 三档图，按 CPU 长度上界选择，保留压缩 KV 和索引键写入。长图仍依赖原生 SMLA 和 QLI。Engram 投影列分片后聚合 |
| 采样和通信 | [spec_decode.py](https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/spec_decode.py#L324-L380) 用 UbMem 窗口、词表分片、MIX BF16 LM Head、验证与采样、目标和草稿数据交接 | 保留 vLLM 主干和草稿调度，优化随机采样前缀和，有边界回退。仍有词表聚合、独立验证、草稿准备与输入整理开销 |

## 早期 TP2 测试的 26 ms 花在哪里

`results/finalA.kernels.csv` 来自计时结束后额外的 128 输入、32 输出请求。以第 0 层 SMLA 的启动作为周期边界，排除首个预填充周期，取 rank 0 的 7 步。下表按同一时轴分段，重叠的共享专家耗时已落在 MoE 段中。分布可通过 `python3 bench/critical.py results/finalA.kernels.csv` 复核。

| 互不重叠的阶段 | ms/step |
|---|---:|
| 主干路由、量化和打包 | 1.966 |
| 主干两次专家矩阵乘，共 40 层 | 8.807 |
| 主干中间激活、重定量和合并 | 1.199 |
| 主干 QKV、压缩和索引 | 2.881 |
| 主干 SMLA | 1.209 |
| 主干输出旋转和 Wo_A、Wo_B | 2.895 |
| 主干 mHC 与相邻归一化 | 1.875 |
| 主干注意力和 FFN 的 80 次 AllReduce | 0.699 |
| 两处 Engram | 0.401 |
| 目标模型尾部、LM Head 与验证采样 | 0.832 |
| 草稿和下一步交接，含输入准备 | 3.132 |
| **合计** | **25.897** |

主干 MoE 占约 46.2%。只去掉主干 AllReduce 即使完全没有其他代价也只能省约 0.70 ms。草稿和交接连同目标尾部已经接近 4 ms。即使所有环节均能随 TP2 升 TP8 线性加速，26.06 / 4 也有 6.52 ms。该除法只表示理想等比例缩放的量级，实际 TP8 要重测。

## 权重流量的量级

`results/audit384.counts.jsonl` 是独立单 DIE 诊断，每种输入记录 256 步。主干每层平均命中约 34.5 个不同专家，草稿约 7.3。按每个命中专家的三块 5120×2304 INT4 权重各计一次，每步逻辑权重体积约 24.8 GB。若 TP2 的命中分布相近，每个 rank 约 12.4 GB，4 ms 内处理完需要约 3.10 TB/s 的等效读速率。这个量不含普通稠密层、scale、KV、激活和通信，也没有通过 HBM 计数器量测，缓存复用会改变实际流量。

同样的路由和位宽若换成理想 TP8，每 rank 的逻辑数据为约 3.1 GB。按 320 而非 288 个物理通道估算，若全部读入约为 3.44 GB。真实模型路由、打包与缓存未必相同。要判定 910 TP8 的极限，优先测实际八个 rank 的真实专家命中、冷权重带宽、通信与整步时延，再评估跨层融合和分片采样。

[Chiro 的实权重记录](https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B/blob/ab88ff84efa7970875f3f8cc38dfcb06c491b154/README.md#L72-L97) 中，A3 模拟 TP8 同置在 2048 输入的两种负载为 28.071 ms、27.219 ms，对应 89.941、183.167 TPS。接受长度分别为 2.525、4.986。这里同样能看到 step 接近而 TPS 差很多。该组为 HTTP 实权重结果，和本次 dummy 引擎计时只做量级参考。
