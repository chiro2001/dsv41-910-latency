# 昇腾 910 实验与实现索引

[当前解码性能](../README.md) · [开发与验证](../AGENTS.md) · [算子清单](kernels-910.md) · [八路测试计划](tp8-plan.md) · [计时方法](measurement.md)

## 八路引擎和算子

| 问题 | 对应实现或报告 |
|---|---|
| 单会话 1M 上限与 128K 解码性能 | [原生边界与缓存复测](../probes/engine8/long_context/README.md#1m-总位置的原生边界) · [每流速度](../probes/engine8/long_context/README.md#1m-配置下的-128k-性能) · [完整步时](../probes/engine8/long_context/README.md#128k-原生解码步分解) · [图内投影](../probes/engine8/long_context/README.md#整批回放与图内接管的差异) · [长输出](../probes/engine8/long_context/README.md#1024-输出复测与-1m-末端) |
| 40 层开发版的整步和中间结果 | [八路正式成绩、逐请求统计、交错快测和草稿回放](../probes/engine8/resident40/results/README.md) |
| 40 层常驻版可以离线核对哪些步骤 | [回放、主干、草稿和调度](../probes/engine8/resident40/README.md)提供合成用例。仓库内[早期完整引擎报告](../probes/engine8/ep_pipeline/PAIR.md#三层草稿注意力入口)的 8.69333 / 9.24477 ms 属于另一版实现 |
| 分摊路由热点后，整步能快多少 | [W1 分组、输出投影与三层草稿](../probes/engine8/ep_pipeline/PAIR.md) 按版本记录整步、P95 与接受计数。[1 / 2 / 4 / 8 路对照](../probes/engine8/ep_scale/README.md)单独分析规模影响 |
| 计算和通信怎样重叠 | [预取与共享专家](../probes/engine8/ep_prefetch/README.md) · [位图调度](../probes/engine8/ep_bitmap/README.md) · [分块规约](../probes/engine8/fast8/README.md) · [AllGather 边界探针](../probes/engine8/gather_boundary/) |
| 从哪一层开始等待 | [两层调度](superkernel-schedule.md) · [核内双分支](two-layer-flow.md#核内调度与双流对照) · [共享专家等待](two-layer-flow.md#共享专家应该等在哪里) · [跨层流水](two-layer-flow.md#裁剪引擎中的-37-处跨层流水) · [W2 和下层投影](../probes/engine8/w2_pipeline/README.md) |
| 如何核对图间及单算子耗时 | [T5 至 T6 的空闲区间](decode-priorities.md) · [单 DIE 测量](a3-single-die.md) · [离线复算](../bench/a3_single_die.py) · [混合核探针](../probes/engine8/w2_pipeline/README.md#在混合核内部调度两条专家分支) |
| 怎样拆分草稿和主干 | [草稿取行](../probes/engine8/draft_ordered/README.md) · [草稿 W1](../probes/engine8/draft_w1/README.md) · [投影和注意力](../probes/engine8/qa_attention/README.md) · [6V 注意力](../probes/engine8/attention6/README.md) · [Engram](../probes/engine8/engram_wkv/README.md) |
| 怎样定位专家瓶颈 | [W1](../probes/engine8/w1_stagger/README.md) · [W2](../probes/engine8/w2_layout/README.md) · [共享下投影](../probes/engine8/shared_down/README.md) · [主干 NZ 专家](tp8-nz-worker.md) · [W2 对齐](tp8-w2-pad.md) · [本地输出投影](tp8-wo-worker.md) |

| 模块 | 源码与实验 |
|---|---|
| W4A8 路由专家 | [INT4 Cube 流水](../moe/a3_stream.asc)、[激活、再量化与合并](../moe/a3_vector.asc)、[与 CANN 的对照](w4a8-ep8.md) |
| mHC 与投影融合 | [mHC](../mhc/exact/fast/kernel.asc)、[门控融合](../probes/w4a8/gate.asc)、[跨层边界](../probes/w4a8/join.py) |
| Attention | [QKV](../qkv/packed.asc)、[SMLA 与索引](../attention/attention910.py)、[TP8 Wo_A](../probes/w4a8/wogen.py) |
| 调度与回放 | [vLLM 插件](../runner/)、[43 层图](../probes/w4a8/faststack.py)、[独立权重对照](../probes/w4a8/rank_probe.py)、[43 层融合实验](../probes/w4a8/p0rank.py)、[EP8](ep8-screen.md) |
| 架构参考 | [950DT 的时延来源](why-4ms.md)、[Track F 移植分析](yuan-superkernel-910.md)、[PyPTO 对照](pypto-910.md) |

## 复核入口

[八路验证](agent-bench8.md)包含[通信对照](agent-bench8.md#无权重八路通信对照)、[单设备 Wo](agent-bench8.md#单设备快速排查-wo-投影)、[按核数分配](agent-bench8.md#tp8-按核数选专家排布)、[复用测试](agent-bench8.md#tp8-复用测试)、[纯 TP8 分核](agent-bench8.md#纯-tp8-分核对照)、[EP8 双流](agent-bench8.md#ep8-共享专家与路由专家并行)、[增量验证](agent-bench8.md#增量验证)和[分项计时](agent-bench8.md#逐算子计时和反馈)。另见[离线复核](reproduce.md)、[微基准](micro-910.md)、[双机配对协议](paired-a3.md)、[核数对照](core-grid.md)及[分页注意力与双量化](shard-engine.md#分页注意力和双量化)。

## 历史测量

以下记录涵盖单分片、裁剪引擎和局部回放。只有配置、权重复用、接受方式和计时边界都一致的同轮数据才适合做差。

| 实验范围 | 度量结果 | 如何解读 |
|---|---:|---|
| [A3 单 DIE，T6 与 T5 图优化](a3-single-die.md)，128 / 2048 输入 | **6.573 / 6.950 ms** | 2,004 个稳态间隔，未开启 profiler。与下列不同配置分开看 |
| [A3 单 DIE，EP8 位置查表和输出合并](tail-910.md)，128 / 2048 输入 | **9.897 / 10.968 ms** | 专家网格 20，无跨卡通信，dummy 权重 |
| [A3 双 DIE，纯 TP8 位置查表和输出合并](tail-910.md)，128 / 2048 输入 | **11.068 / 12.109 ms** | 专家网格 24，两路归约，dummy 权重 |
| [A3 双 DIE，纯 TP8 分核并行](core-grid.md#纯-tp8-分核并行)，128 / 2048 输入，512 输出 | **11.367 / 12.473 ms** | 自动选 24 块，串行组 12.122 / 13.204 ms。两分片、dummy 权重、原生拒绝采样 |
| [A3 双 DIE，EP8 共享专家并行](core-grid.md#ep8-共享专家并行)，128 / 2048 输入，512 输出 | **11.787 / 12.918 ms** | 自动选择 24 块，串行组 12.225 / 13.473 ms。两分片、dummy 权重、原生拒绝采样，协议见下文 |
| [A3 双 DIE，纯 TP8 复用组](tp8-reuse.md)，同负载 | **11.926 / 12.975 ms** | W2 物理 K=320。两路 HCCL 和八卡同步成本不同 |
| [A3 双 DIE，W1 复用与草稿偏置](tp8-t6-draft-probe.md)，128 / 2048 输入，512 输出 | **TP8 12.276 / 13.650 ms** | 两个物理分片，dummy 权重、原生拒绝采样，同轮基线 12.549 / 14.136 ms。仅在分片实验中显式开启 |
| [A3 双 DIE，逆旋转和共享专家加法融合](shard-engine.md#逆旋转和共享专家加法融合)，128 / 2048 输入，512 输出 | **EP8 12.707 / 14.482 ms，TP8 12.698 / 14.239 ms** | 双分片，原生拒绝采样。各布局每步各少 43 次独立逆旋转和 43 次独立加法。EP8 长输入单用逆旋转为 14.468 ms |
| [A3 单 DIE，相同融合](shard-engine.md#逆旋转和共享专家加法融合)，同负载 | **EP8 11.399 / 12.909 ms，TP8 11.651 / 13.341 ms** | 单分片，引擎含主干、草稿与采样，无跨卡通信。与下方 8.420 ms 的计算回放范围不同 |
| [A3 双 DIE，索引稀疏注意力](shard-engine.md#索引稀疏注意力)，128 / 2048 输入，512 输出 | **EP8 13.041 / 14.633 ms，TP8 13.114 / 14.428 ms** | 仅两个物理分片，dummy 权重与原生拒绝采样。保留 Top-K，按索引读取长上下文的压缩 KV。与下行同口径 |
| [A3 双 DIE，原生拒绝采样](shard-engine.md#双-die-拒绝采样复测)，128 / 2048 输入，512 输出 | **EP8 13.242 / 15.245 ms，TP8 13.213 / 14.927 ms** | 两个物理分片，dummy 权重。逐组复核了同布局的预热、六个生成序列和接受计数 |
| [A3 双 DIE，TP8 尺寸引擎](shard-engine.md)，128 输入，512 输出 | **31.298 → 18.101 → 16.037 → 14.375 → 13.161 ms/step** | 合成接受。逐步加入 NZ 专家、辅助算子与分档图、共享 W8、Engram 分列及 mHC 融合，最后加入分页注意力和双量化 |
| [A3 双 DIE，EP8 尺寸引擎](shard-engine.md)，同负载 | **27.686 → 23.558 → 18.816 → 16.092 → 14.360 → 13.137 ms/step** | 合成接受。原生、fast-qb、EP8 专家、Wo 与辅助优化、共享 W8 与两类投影优化、分页注意力。其余六个 rank 不参与 |
| [A3 TP2 引擎](engine.md)，128 输入，1280 输出 | **40.103 → 26.568 ms/step** | 同配置减少 33.75%，实测 decode 116.33 → 175.47 token/s。采用 dummy 权重与合成接受判定 |
| [EP8 最忙分组回放](ep8-worker.md)，43 层单分片 | **17.066 → 13.389 ms** | 同轮只替换主干和草稿路由专家，192 对均更快。无真实通信，已提供 AllGather 下的八路测试组 |
| [主干 W1 激活复用](tp8-nz-resident.md)，43 层 TP8 单分片 | **8.825 → 8.788 ms** | 维持 W1 的 576 列 NZ 布局。两组权重共 192 对，188 对更快 |
| [ModelSlim NZ 草稿](tp8-nz-draft.md)，43 层 TP8 单分片 | **10.941 → 10.563 ms** | 只替换草稿路由专家。用短前缀注意力及主干共享加法融合后为 8.869 ms |
| [ModelSlim NZ 回放](tp8-nz-rank.md)，43 层 TP8 单分片 | **19.660 → 11.670 ms** | 只替换主干路由专家。再加投影与短前缀优化为 9.522 ms，保留原生草稿专家 |
| [256 条路由复测](tp8-long.md)，TP8 单分片 | **12.858 → 8.439 ms** | 早期自研 NZ 与同轮最快组合，下降 34.37%，P95 为 8.509 ms。短前缀，逐层独立 dummy 权重 |
| [TP8 单分片](tp8-window.md)，40 层主干与 3 层草稿 | **8.695 → 8.420 ms** | 补齐 5 层滑窗，P95 为 8.483 ms。逐层独立 dummy 专家权重，无通信及完整采样 |
| [TP8 尺寸、两 rank 归约](yuan-fastpath.md) | **16.332 → 12.842 ms** | 主干循环使用 4 组专家权重，86 次两路 HCCL 归约。与上一行的权重复用、路由均不同 |

**单分片优化记录**　各组均在同轮对照，跨组的耗时差不能直接归到某个算子。

- 注意力包括 [Q_B 投影与部分旋转](tp8-query.md)、[压缩 KV 写回](tp8-compressed.md)、[连续前缀注意力](tp8-short.md)、[逆旋转与 C2 投影](tp8-rotation.md)、[Wo_B 累加顺序](tp8-output.md)。
- 专家计算包括 [Top-K 顺序执行](tp8-flat.md)、[门控复用](tp8-gate.md)、[W1 片上复用](tp8-resident.md)、[W2 预排布](tp8-down.md)、[双量化与共享专家](tp8-shared.md)。
- 早期对照包括 [INT4 权重排布与 EP](tp8-fusion.md)、[PTODSL 混合编译](pto-mix.md)、[576 列投影](tp8-projection.md)和 [PTO S4 点积](pto-s4.md)。

每轮 4.661 token 是裁剪引擎对照中给定的合成期望。单分片和两 rank 回放不产出 token，不用于换算八卡 TPS。全部引擎请求都用程序生成的输入，测试不涉及线上用户请求。

## 参考与许可

本项目参考 [linfeng-yuan 的 vLLM-Ascend 分支](https://github.com/linfeng-yuan/vllm-ascend/tree/feat/dsv41-low-latency-tp8) 和 [Ascend DSV4.1 Kernels](https://github.com/linfeng-yuan/ascend-dsv41-kernels)。A3 实验采用整数 W4A8 路由专家。950DT 的 MXFP4 与多层 Track F 数据只用于架构比较。

自研代码和本项目的实验文档采用 [MIT + No Capture License 1.1](../LICENSE)，属于源码可用许可，含适用范围限制。许可模板来自 [the-shop/mitnc](https://github.com/the-shop/mitnc/tree/v1.1)。vLLM、vLLM-Ascend、CANN、模型、分词器和其他外部依赖分别适用其原有条款。本仓库不分发这些依赖或模型参数。
