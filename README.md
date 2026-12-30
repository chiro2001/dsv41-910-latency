# DeepSeek V4.1 Flash on Ascend 910B / 910C

**八卡测试入口**　A2 / A3 测试以[当前队列](docs/agent-next.md)为准。[两组八路交叉验证](docs/paired-a3.md)仍暂停。`quick-check` 不加载模型，查表可能首次编译。八卡筛选用 `--weights dummy`，真实权重验收可用 `--eval-prompts` 复用同一引擎。另见[单卡微基准](docs/micro-910.md)和[完整指南](docs/agent-bench8.md)。

**W4A8 低时延推理实验** · [MITNC-1.1](LICENSE) · [算子清单与 SuperKernel](docs/kernels-910.md) · [八卡验证计划](docs/tp8-plan.md) · [计时方法](docs/measurement.md)

本项目研究如何降低昇腾 A2 和 A3 上 DeepSeek V4.1 Flash 的单请求解码时延。目标配置为八路 TP8、BS=1、DSpark K=5，路由专家分别验证 EP8 与纯 TP8。仓库包含 Ascend C 算子、vLLM-Ascend worker 插件、路由回放和可离线复核的测量数据。

**[四路协作 W1 与草稿准备](probes/engine8/ep_pipeline/PAIR.md)**　同机八路、自然路由、真实拒绝采样，1214 W4A8 dummy 完整引擎 L128 / L2048 实测 9.59860 / 10.20312 ms。真权重精度和场景测量独立验收。

**[A3 同机 1 / 2 / 4 / 8 DIE 归因](probes/engine8/ep_scale/README.md)**　固定每路分片和八路候选算子，L128 dummy 引擎短测为 9.14 / 11.50 / 11.72 / 12.99 ms。增量主要出现在主干图。附专家负载、规约节奏、主机和拓扑对照。

**[A3 八路图内融合与分块规约](probes/engine8/fast8/README.md)**　同机 8 个 910C DIE，TP8 + EP8，1214 W4A8 dummy，BS=1，DSpark K=5，真实拒绝采样。对照为下方位图版本。在 40 层门控、30 层注意力和 88 次图内规约的基础上，启用 `--ep-fast8-schedule grouped` 合并 W2 与发送、加速长输入索引，并按接收方分批等待写入完成。L128 / L2048 四种子平均步时为 **10.987 / 11.743 ms**，较位图对照缩短 13.49% / 15.56%。37 条输出与计数一致。仅限 A3 实验，首次冷启动超时和重测条件见链接。真实权重、生产稳定性待验。

**[A3 八路 TP8 + EP8](probes/engine8/ep_bitmap/README.md)**　8 个 910C DIE、1214 W4A8 dummy、BS=1、DSpark K=5、真实拒绝采样、确定性原生归约。在[预取、共享专家分流和稀疏注意力](probes/engine8/ep_prefetch/README.md)之上并行执行 Top6 与激活量化，按本地专家位图执行 W1。同版本四种子，L128 / L2048 平均步时从 13.053 / 14.192 ms 降至 **12.701 / 13.907 ms**，37 条输出与计数一致。真实权重精度与吞吐待验。

**[A3 单 DIE 最新实测](docs/a3-single-die.md)**　单请求、DSpark K=5、真实拒绝采样。在按行交接和提前读取 KV 的基础上合并草稿输入准备，两次启动合并后，L128 / L2048 平均 **6.1425 / 6.5152 ms**，P95 为 **7.2421 / 7.5919 ms**。可[核验草稿投影取行](probes/engine8/draft_ordered/README.md)。裁剪 dummy 模型模拟 EP8 的一个分片，不含八路通信。可[单测草稿 W1](probes/engine8/draft_w1/README.md)、[离线复算](bench/a3_single_die.py)、[单测投影和注意力](probes/engine8/qa_attention/README.md)、[单测共享下投影](probes/engine8/shared_down/README.md)、[单测 6V 注意力](probes/engine8/attention6/README.md)、[单测 W2](probes/engine8/w2_layout/README.md)、[单测 W1](probes/engine8/w1_stagger/README.md)或[单测 Engram WKV](probes/engine8/engram_wkv/README.md)。

**[多层 SuperKernel 调度设计与两层验证](docs/superkernel-schedule.md)**　对比 20C/40V 与 24C/48V 的资源分配，说明 W2 在何时等待共享专家，并列出两层实测、跨构建回退和 64 GiB 显存限制。

**[T5 到 T6 的空闲时间和解码优化优先级](docs/decode-priorities.md)**　对照 CPU 提交、设备空闲、Engram 双流和主图回放，列出裁剪整步结果与下一轮通信实验。

**[两层 W2 流水与分块归约](docs/two-layer-flow.md)**　对比两种网格的 Top6、W2 分块通知与共享专家等待，附独立的路由和双 DIE 通信探针。

**[SuperKernel 内部的双分支调度](docs/two-layer-flow.md#核内调度与双流对照)**　T6 在一个跨层边界内并行执行 Gate 和共享上投影、Top6 和共享激活、路由 W1 和共享下投影，再进入 W2、双端交换和下层投影。[复测入口](probes/engine8/w2_pipeline/README.md#在混合核内部调度两条专家分支)提供 20C 和 24C 两套调度。

**[W1 到下层投影的跨层设备测试](probes/engine8/w2_pipeline/README.md)**　无需模型权重即可核对激活、W2、双端发送和下层投影，单独测量[共享专家的等待位置](docs/two-layer-flow.md#共享专家应该等在哪里)。附[两台 910C 的独立对照与裁剪引擎结果](docs/two-layer-flow.md#裁剪引擎中的-37-处跨层流水)。

| 实验范围 | 度量结果 | 如何解读 |
|---|---:|---|
| [A3 单 DIE，T6 与 T5 图优化](docs/a3-single-die.md)，128 / 2048 输入 | **6.573 / 6.950 ms** | 2,004 个稳态间隔，未开启 profiler。与下列不同配置分开看 |
| [A3 单 DIE，EP8 位置查表和输出合并](docs/tail-910.md)，128 / 2048 输入 | **9.897 / 10.968 ms** | 专家网格 20，无跨卡通信，dummy 权重 |
| [A3 双 DIE，纯 TP8 位置查表和输出合并](docs/tail-910.md)，128 / 2048 输入 | **11.068 / 12.109 ms** | 专家网格 24，两路归约，dummy 权重 |
| [A3 双 DIE，纯 TP8 分核并行](docs/core-grid.md#纯-tp8-分核并行)，128 / 2048 输入，512 输出 | **11.367 / 12.473 ms** | 自动选 24 块，串行组 12.122 / 13.204 ms。两分片、dummy 权重、原生拒绝采样 |
| [A3 双 DIE，EP8 共享专家并行](docs/core-grid.md#ep8-共享专家并行)，128 / 2048 输入，512 输出 | **11.787 / 12.918 ms** | 自动选择 24 块，串行组 12.225 / 13.473 ms。两分片、dummy 权重、原生拒绝采样，协议见下文 |
| [A3 双 DIE，纯 TP8 复用组](docs/tp8-reuse.md)，同负载 | **11.926 / 12.975 ms** | W2 物理 K=320。两路 HCCL 和八卡同步成本不同 |
| [A3 双 DIE，W1 复用与草稿偏置](docs/tp8-t6-draft-probe.md)，128 / 2048 输入，512 输出 | **TP8 12.276 / 13.650 ms** | 两个物理分片，dummy 权重、原生拒绝采样，同轮基线 12.549 / 14.136 ms。仅在分片实验中显式开启 |
| [A3 双 DIE，逆旋转和共享专家加法融合](docs/shard-engine.md#逆旋转和共享专家加法融合)，128 / 2048 输入，512 输出 | **EP8 12.707 / 14.482 ms，TP8 12.698 / 14.239 ms** | 双分片，原生拒绝采样。各布局每步各少 43 次独立逆旋转和 43 次独立加法。EP8 长输入单用逆旋转为 14.468 ms |
| [A3 单 DIE，相同融合](docs/shard-engine.md#逆旋转和共享专家加法融合)，同负载 | **EP8 11.399 / 12.909 ms，TP8 11.651 / 13.341 ms** | 单分片，引擎含主干、草稿与采样，无跨卡通信。与下方 8.420 ms 的计算回放范围不同 |
| [A3 双 DIE，索引稀疏注意力](docs/shard-engine.md#索引稀疏注意力)，128 / 2048 输入，512 输出 | **EP8 13.041 / 14.633 ms，TP8 13.114 / 14.428 ms** | 仅两个物理分片，dummy 权重与原生拒绝采样。保留 Top-K，按索引读取长上下文的压缩 KV。与下行同口径 |
| [A3 双 DIE，原生拒绝采样](docs/shard-engine.md#双-die-拒绝采样复测)，128 / 2048 输入，512 输出 | **EP8 13.242 / 15.245 ms，TP8 13.213 / 14.927 ms** | 两个物理分片，dummy 权重。逐组复核了同布局的预热、六个生成序列和接受计数 |
| [A3 双 DIE，TP8 尺寸引擎](docs/shard-engine.md)，128 输入，512 输出 | **31.298 → 18.101 → 16.037 → 14.375 → 13.161 ms/step** | 合成接受。逐步加入 NZ 专家、辅助算子与分档图、共享 W8、Engram 分列及 mHC 融合，最后加入分页注意力和双量化 |
| [A3 双 DIE，EP8 尺寸引擎](docs/shard-engine.md)，同负载 | **27.686 → 23.558 → 18.816 → 16.092 → 14.360 → 13.137 ms/step** | 合成接受。原生、fast-qb、EP8 专家、Wo 与辅助优化、共享 W8 与两类投影优化、分页注意力。其余六个 rank 不参与 |
| [A3 TP2 引擎](docs/engine.md)，128 输入，1280 输出 | **40.103 → 26.568 ms/step** | 同配置减少 33.75%，实测 decode 116.33 → 175.47 token/s。采用 dummy 权重与合成接受判定 |
| [EP8 最忙分组回放](docs/ep8-worker.md)，43 层单分片 | **17.066 → 13.389 ms** | 同轮只替换主干和草稿路由专家，192 对均更快。无真实通信，已提供 AllGather 下的八路测试组 |
| [主干 W1 激活复用](docs/tp8-nz-resident.md)，43 层 TP8 单分片 | **8.825 → 8.788 ms** | 维持 W1 的 576 列 NZ 布局。两组权重共 192 对，188 对更快 |
| [ModelSlim NZ 草稿](docs/tp8-nz-draft.md)，43 层 TP8 单分片 | **10.941 → 10.563 ms** | 只替换草稿路由专家。用短前缀注意力及主干共享加法融合后为 8.869 ms |
| [ModelSlim NZ 回放](docs/tp8-nz-rank.md)，43 层 TP8 单分片 | **19.660 → 11.670 ms** | 只替换主干路由专家。再加投影与短前缀优化为 9.522 ms，保留原生草稿专家 |
| [256 条路由复测](docs/tp8-long.md)，TP8 单分片 | **12.858 → 8.439 ms** | 早期自研 NZ 与同轮最快组合，下降 34.37%，P95 为 8.509 ms。短前缀，逐层独立 dummy 权重 |
| [TP8 单分片](docs/tp8-window.md)，40 层主干与 3 层草稿 | **8.695 → 8.420 ms** | 补齐 5 层滑窗，P95 为 8.483 ms。逐层独立 dummy 专家权重，无通信及完整采样 |
| [TP8 尺寸、两 rank 归约](docs/yuan-fastpath.md) | **16.332 → 12.842 ms** | 主干循环使用 4 组专家权重，86 次两路 HCCL 归约。与上一行的权重复用、路由均不同 |

**单分片优化记录**　各组均在同轮对照，跨组的耗时差不能直接归到某个算子。

- 注意力包括 [Q_B 投影与部分旋转](docs/tp8-query.md)、[压缩 KV 写回](docs/tp8-compressed.md)、[连续前缀注意力](docs/tp8-short.md)、[逆旋转与 C2 投影](docs/tp8-rotation.md)、[Wo_B 累加顺序](docs/tp8-output.md)。
- 专家计算包括 [Top-K 顺序执行](docs/tp8-flat.md)、[门控复用](docs/tp8-gate.md)、[W1 片上复用](docs/tp8-resident.md)、[W2 预排布](docs/tp8-down.md)、[双量化与共享专家](docs/tp8-shared.md)。
- 早期对照包括 [INT4 权重排布与 EP](docs/tp8-fusion.md)、[PTODSL 混合编译](docs/pto-mix.md)、[576 列投影](docs/tp8-projection.md)和 [PTO S4 点积](docs/pto-s4.md)。

每轮 4.661 token 是裁剪引擎对照中给定的合成期望。单分片和两 rank 回放不产出 token，不用于换算八卡 TPS。全部引擎请求都用程序生成的输入，测试不涉及线上用户请求。

## A2 / A3 单机八路真实权重测试

已准备好完整 1017 或 1214 W4A8 权重、重组 Engram 且有权使用 8 个逻辑设备时，可直接运行下列命令。详见[内网 Agent 操作指南](docs/agent-bench8.md)。

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend ./bench8.sh
```

脚本自动识别 A2 / A3，分别选用 vLLM-Ascend 0.35 的 openEuler 镜像 `v0.35.0rc1-openeuler` / `v0.35.0rc1-a3-openeuler`。内网已预载镜像时加 `--offline`，自定义基础镜像用 `--base-image`。默认构建后执行 HCCL 预检及 TP8 原生和优化两组。加 `--profiles native,fast,native-ep,fast-ep` 可同时测试 TP8+EP8。用 `--profiles native,fast,fast-qb,fast-qb-wo` 分别验证 Q_B 融合及 [Wo_A、Wo_B 本地投影](docs/tp8-wo-worker.md)。原生与优化路径都使用真实接受判定。单分片实验结果另列。

优先测试[主干路由专家](docs/tp8-nz-worker.md)可在上述命令后加 `--profiles native,nz`。确认一致后，用 `--profiles native,nz,fast-qb-wo,fast-qb-wo-nz` 测量组合。含 TP8 专家的配置会[自动检查 W2 对齐](docs/tp8-w2-pad.md)，必要时对原生组与优化组同时补零。

### 给八卡验证 Agent 的增量测试清单

检查真实权重前可以先做[无权重八路通信对照](docs/agent-bench8.md#无权重八路通信对照)。`./bench8.sh comm-check --offline --version 0.35` 在相同八路上比较镜像默认配置和显式的通信展开模式，报告 88 次 BF16 归约的图回放时间与数值一致性。完整引擎默认沿用镜像设置。

910B 和 910C 可先用 [Wo 单设备探针](docs/agent-bench8.md#单设备快速排查-wo-投影)核对 BF16 累加顺序。要比较 TP8 的 20 核和 24 核专家排布，在设置好模型和设备后运行 `./bench8.sh --version 0.35 --offline --suite core --diagnose --operators`。该套件按每个 rank 可用的 Cube、Vector 数量选核。参见[验证方法](docs/agent-bench8.md#tp8-按核数选专家排布)和[裁剪实测](docs/core-grid.md)。

已确认 TP8 的 W2 物理 K=320 时，优先按[最新增量测试](docs/agent-bench8.md#tp8-复用测试)跑 `native,fast-qb,fast-qb-wo-add-dq,fast-qb-wo-reuse-dq`。最后一组增加 W1、草稿采样、C2、mHC 和跨层 KV 复用。[单分片与双分片实验](docs/tp8-reuse.md)仅用于选候选，真实权重和八路通信仍需实测。

**循环测试建议**　只执行[当前任务指定的优先级](docs/agent-next.md)。需要比较共享与路由专家分核时，参考[TP8](docs/agent-bench8.md#纯-tp8-分核对照)和[EP8](docs/agent-bench8.md#ep8-共享专家与路由专家并行)的独立说明。

在常规基线之外，优先验证下列两条路径。可合入同一轮，已在同一轮选中的组无需重复添加。A2 和 A3 使用相同的配置名。先测 EP8 的连续专家归属，再测纯 TP8 的 W2 补齐和 NZ 直读。两种并行方式分别与自己的原生组比较。

| 顺序 | 同轮对照 | 需要回答的问题 |
|---|---|---|
| 1 | `native-ep,fast-qb-ep,fast-qb-stream-ep,fast-qb-wo-stream-ep,fast-qb-wo-stream-aux-ep,fast-qb-wo-stream-aux-w8-ep` | 先替换主干和草稿路由专家，再替换 Wo_A、Wo_B，再测辅助算子、分档图和共享专家投影。确认 AllGather、每个 rank 的归属与 40+3 层覆盖 |
| 2 | `native,fast-qb,fast-qb-wo,fast-qb-wo-nz,fast-qb-wo-nz-draft,fast-qb-wo-nz-draft-aux,fast-qb-wo-nz-draft-aux-w8` | 依次确认 Wo、主干 NZ 专家、草稿 NZ 专家、辅助算子、分档图和共享专家投影的增量收益，记录 W2 实际 K |

要分离每项增益，按[八卡增量验证](docs/agent-bench8.md#增量验证)增加中间组。W8 只改共享专家的两次投影，路由专家保持 W4A8。运行 `--suite overlap-ep` 可[单独比较 EP8 串行和双流](docs/agent-bench8.md#ep8-共享专家与路由专家并行)，不更改默认通信设置。另见[分页和双量化的独立对照](docs/shard-engine.md#分页注意力和双量化)。

使用 `--diagnose --operators` 在正式计时后额外采集设备事件和 rank 0 的算子时间，见[测试命令与反馈字段](docs/agent-bench8.md#逐算子计时和反馈)。贪心结果不一致的组单列，同轮其他组可用 `report --profiles` 独立复核。以平均 step、P95 和真实接受长度分别判断速度和稳定性。

## 快速复核

有 Python 3.12 和 NumPy 即可离线重算表中的指标，无需 NPU 或模型文件。

```bash
git clone https://github.com/chiro2001/dsv41-910-latency.git
cd dsv41-910-latency
python3 -m pip install numpy
bash bench/verify_public.sh
```

这组检查会比较 5 对引擎记录中的 token ID，重算 TP8 分片和 EP8 回放统计，并从设备相对时间线还原耗时分布。生成步骤在 [A3 复跑说明](docs/reproduce.md)。

## 从哪里开始读

| 模块 | 源码与实验 |
|---|---|
| W4A8 路由专家 | [INT4 Cube 流水](moe/a3_stream.asc)、[激活、再量化与合并](moe/a3_vector.asc)、[与 CANN 的对照](docs/w4a8-ep8.md) |
| mHC 与投影融合 | [mHC](mhc/exact/fast/kernel.asc)、[门控融合](probes/w4a8/gate.asc)、[跨层边界](probes/w4a8/join.py) |
| Attention | [QKV](qkv/packed.asc)、[SMLA 与索引](attention/attention910.py)、[TP8 Wo_A](probes/w4a8/wogen.py) |
| 调度与回放 | [vLLM 插件](runner/)、[43 层图](probes/w4a8/faststack.py)、[独立权重对照](probes/w4a8/rank_probe.py)、[43 层融合实验](probes/w4a8/p0rank.py)、[EP8](docs/ep8-screen.md) |
| 架构参考 | [950DT 的时延来源](docs/why-4ms.md)、[Track F 移植分析](docs/yuan-superkernel-910.md)、[PyPTO 对照](docs/pypto-910.md) |

## 参考与许可

本项目参考 [linfeng-yuan 的 vLLM-Ascend 分支](https://github.com/linfeng-yuan/vllm-ascend/tree/feat/dsv41-low-latency-tp8) 和 [Ascend DSV4.1 Kernels](https://github.com/linfeng-yuan/ascend-dsv41-kernels)。A3 实验采用整数 W4A8 路由专家。950DT 的 MXFP4 与多层 Track F 数据只用于架构比较。

自研代码和本项目的实验文档采用 [MIT + No Capture License 1.1](LICENSE)，属于源码可用许可，含适用范围限制。许可模板来自 [the-shop/mitnc](https://github.com/the-shop/mitnc/tree/v1.1)。vLLM、vLLM-Ascend、CANN、模型、分词器和其他外部依赖分别适用其原有条款。本仓库不分发这些依赖或模型参数。
