# Yuan 的多层 SuperKernel 能否移植到昇腾 910

后续进展见 [910 多层调度设计与两层验证](superkernel-schedule.md)，包括双流与提前融合的对照、跨层预取和同步方案。

2026-12-25 记录。**公开仓库里有编译前的 Python DSL。现有 Track F 多层内核无法靠修改编译目标直接部署到 A2/A3。** 建议保留多层执行顺序、分块思路和跨层预取，在 910 上用原生 Ascend C 先验证两层。当前只有 A3 单卡双 DIE 的 TP2 实测，尚未在 910 上编译或运行 Yuan 的 Track F，也没有 EP8 整步结果。能否进入 10 ms 以内仍待验证。

## 先区分三组数据

| 来源 | 硬件和测量范围 | 平均 step | 每轮产出 | Decode TPS |
|---|---|---:|---:|---:|
| [Yuan PR #27451][pr] | 8 × 950DT，TP8，四组流式请求 | 3.641 ms | 4.661 | 1281.95 |
| [内核仓库 AOT 验收][serving] | 950DT TP8，服务后端 `bfbb085`，四组流式请求 | 3.5297 ms | 4.650501 | 1319.72 |
| [本项目 matched0 → matched1](../results/stage.csv) | A3 TP2，128 输入、1280 输出，worker 稳态间隔 | 40.103 → 26.568 ms | 合成期望 4.661 | 引擎实测 116.33 → 175.47 |
| [本项目 finalA](../results/stage.csv) | A3 TP2，128 输入、384 输出，同上 | 26.062 ms | 合成期望 4.661 | 引擎实测 176.44 |

PR 报告每步 89 个 kernel。AOT 验收在 rank 0 相邻 Markov 启动之间数到 38 个内部窗口各 49 个 kernel，首尾为 62 和 52。该次 profile 中 Track F 各位置耗时中位数之和为 2909.32 µs，设备时间合计 3594.60 µs。服务计时来自另一次无 profile 的运行。两份报告的代码和统计条件不同，不能把差值单独归功于 AOT 或多层融合。

本项目保留 40 层主干、3 层 DSpark、K=5、BS=1，使用裁剪的 W4A8 dummy 权重和合成接受判定。按 PR 口径折算用 `4661 / step_ms`，含主模型补充的一个 token。`matched1` 折算 175.44 TPS，`finalA` 折算 178.84 TPS。10 ms 对应 466.1 TPS，4 ms 对应 1165.25 TPS。实际输出质量和接受长度需另用真实权重验证。详见[统计方法](measurement.md)和[完整时间线](why-4ms.md)。

## 从哪一层源码开始读

下列链接固定到核查时的提交。vLLM 宿主为 `linfeng-yuan/vllm-ascend` 的 `2fc94e5`，内核为 `linfeng-yuan/ascend-dsv41-kernels` 的 `ascendc` 分支 `208b2fc`。AOT 报告另有自己的版本记录。

| 文件 | 关键行为 | 移植时保留或替换的部分 |
|---|---|---|
| [宿主 fused_layer.py][host]、[moe.py][host-moe] | 组织连续层，选 TP8 特化路径。要求关闭 EP，路由专家为 FP4，量化块 32 × 32 | 参考层分组和输入输出约定。EP8 需另做专家分发及合并 |
| [group_compose.py 的入口][dispatch]、[设备侧循环][loop] | 先匹配 AOT，回退时导入 `cannbotdsl`。一次启动内按 `dsl.range(n_layers)` 逐层读取地址表 | 保留描述符表、残差双缓冲和层边界。普通版每层 34 个指针槽，内联 C1 版 38 个槽 |
| [单层 compose.py][single]、[多层 _run_one_layer][layer] | 依次执行 QKV、MLA、输出投影和路由、专家计算、层尾处理。组首可从 MLA 开始，组尾可只返回 MoE 结果 | 保留分阶段的依赖顺序，逐段验证每个阶段写出的张量 |
| [w4a.py][w4a]、[w4b.py][w4b]、[跨层预取][overlap] | W4A 含输出投影、归约、mHC 和路由。W4B 用 Vector 做归约、mHC、归一化和量化，同时 Cube 预取下一层 QKV_A 到 L1 | W4A、W4B 是阶段名。910 的 W4A8 指权重和激活位宽，需重新设计数据布局 |
| [fp4_moe.py][fp4]、[mxfp8_linear.py][fp8] | 直接传入 `mx_scale` 并使用 `matmul(..., mx_mode=True)` | 参考流水和权重预取，用已有整数实现替换 MX 计算 |
| [ascendc/export.py][export]、[构建文档][build] | DSL 导出独立的 `.asc` 源文件，随后 Bisheng 以 `dav-3510` 编译共享库 | 生成代码可核对同步及访存细节。优先从上面的 DSL 还原调度 |

## 910 上必须解决的问题

### 编译目标和数值格式

[CANNBot-DSL 公开配套表][cbd]列出 950PR/950DT、架构 3510，未列出 910 的 2201 后端。[Triton-Ascend][triton] 支持 A2/A3，可单独评估 Engram、采样、元数据等辅助算子。Track F 主循环依赖 CANNBot-DSL。即使能编译辅助算子，主循环仍要适配。

[昇腾 Mmad 接口][mmad]将带缩放的矩阵乘列为 950PR/DT 能力。Yuan 使用 MXFP4 专家和 MXFP8 等路径。当前 A3 使用 W8A8 QKV、W4A8 路由专家和 BF16 输出投影。[本地 MoE 实现](../moe/A3_STREAM.md)将 INT8 激活拆成两行有符号 INT4，用 INT32 累加后缩放、合并。激活拆分、权重打包、缩放位置和输出精度都要保留并校验。

### 常驻核数和同步

[运行时检查][caps]要求 950DT 32/64 或 36/72，检查完整流配额。部分 AOT 入口支持 28/56、32/64、36/72，Track F 的 DSL 回退要求 32/64。构建文档中的 Grid24 指 24 个编译入口，不能据此推断能跑 24 个 Cube。[本机 A3 单 DIE](../moe/A3.md)有 24 个 Cube 和 48 个 Vector。A2 实际可用核数和流配额需另查。

按 [CoreGrid][grid]、[TP8 常量][config]和 [W4B 的 peer 握手][peer]推导，启用 mHC 的 W4B 路径按下表分工。编号从 0 开始。

| Vector 编号 | 任务 |
|---|---|
| 0–39 | 40 个宽 128 的列分块，覆盖隐藏维 5120 |
| 40 | 推进通信轮次 epoch |
| 41–43 | Sinkhorn 行对 |
| 44–50 | 与其余 7 个 rank 交换同步信号，随后[发布完成标志][done] |

若强行把常驻网格缩到 24/48，编号 48、49、50 没有执行者，三个 peer 的握手会缺失，可能卡在等待中。这是静态推导。需让部分核处理多个 peer，或分阶段复用核，并验证每轮的到达、完成与缓冲区复用。保留原网格、让多余任务分批运行也要先解决全核屏障的常驻要求。

### L1 和跨层预取

按 [a3_stream.asc](../moe/a3_stream.asc) 第 8–13、35–37 行，当前 MoE 输入、权重和缩放双缓冲共占 `2 × (40 + 192 + 8) = 480 KiB`，在该代码的 512 KiB 预算下剩 32 KiB。按 Yuan [预取代码][overlap]，每个 Cube 仅 4 块 FP8 权重就要 `4 × 112 × 512 = 224 KiB`，另需缩放数据。两个数字来自不同实现，仅用来检查直接拼接的可行性。

要测的是 MoE 的 Cube 结束读取后，能否在 Vector 做本层收尾时复用已释放的 L1。先排空旧流水、核对同步标志，再按 910 的 INT8 分块计算预取量。验证预取数据确实由下一层消费，排除重复从全局内存加载。

### EP8 模拟与 TP8 的区别

**2026-12-28 源码复核。** 以下补充面向新版多请求桶，本文前半部分仍分析 208b2fc 的 BS1 Track F。[main a9875f5][multi] 和 [ascendc 91ca706][multi-asc] 两支的核心 AscendC 模块相同。后者保留了旧版生成代码。本次新增的 Verify 覆盖 BS=2/3/4 主干 40 层，Draft v4 覆盖 BS=4 草稿 3 层。每次启动分别让 Cube 和 Vector 循环执行各阶段，见 [Verify 入口][verify-multi]。上游 [R8 实测][multi-results] 在八路 950DT 上交替比较十对，按最慢 rank 计时。Verify BS=3 十对都快，均值降 9.77 μs。BS=2 和 Draft 十对都慢，BS=4 仅一对更快。这些时延不包含完整服务 step，不能替换 BS1 的历史数据。

[路由阶段][multi-moe] 将 384 个专家的去重集合压成 6 个 64 位字，Cube / Vector 按相同升序解包。共享上投影和共享下投影权重预取排在等待路由的前面。该顺序可以借鉴。910 的 W4A8 仍需保持每条 token 和每个专家间的映射、缩放和量化边界。位集只描述哪些专家被选中，无法单独代替路由表。

[W2 读取][multi-w2] 按 rank 和专家奇偶交替选择 4 或 5 个 64 通道块。偶数专家依次为 320、256、256、320、320、256、256、320，奇数互补。八路之和为 2304，288 是平均值。该函数仍按 320 预留槽位，只传输有效片段，比例因子单独读取。文件名中的 ep8 不足以判断启用了专家并行。配套的 [宿主代码][multi-host] 对 TP8 的专家并行开关有明确限制。

使用 `python3 -B probes/w4a8/stripe_traffic.py` 回放仓库已有的两组 256 步合成路由。假设每层每个活跃专家仅冷读一次 W4 主权重，N 为 5120，不含量化参数、激活、重复读和通信。下表统计 40 层 W2 的十进制 MB/步。逐层取最大值再求和，允许每层的最慢 rank 不同。

| 输入长度 | TP8 全部读 320 | 交错切片平均 rank | 交错切片逐层最大 | 逐层最大降幅 |
|---|---:|---:|---:|---:|
| 128 | 1129.670 | 1016.703 | 1031.430 | 8.70% |
| 2048 | 1130.547 | 1017.492 | 1031.949 | 8.72% |

上表只估算有效载荷。910 现有 TP8 兼容方案只对 W2 补零，W1 仍用 288。改成不等宽需要同步重切 W1 的 gate/up、W2 和量化元数据，处理局部激活动态量化及跨 rank 归约差异，实测后才能评估准确率和完整时延。保留 320 的物理步长并不会自动节省显存。

[multi]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54/ascendc/README.md
[multi-asc]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/tree/91ca706616d5821f5e687f65ed3c41473d396600/ascendc
[verify-multi]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54/ascendc/kernels/ep8_tp8_verify_bs4.asc#L9-L46
[multi-results]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54/docs/REFACTOR_ASCENDC_R8.md#L22-L44
[multi-moe]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54/ascendc/stages/stage5_moe.hpp#L8-L103
[multi-w2]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/a9875f5ae558d22e3cb0a7e4b5d96af03e0f5d54/ascendc/stages/detail/routed_w2.hpp#L18-L40
[multi-host]: https://github.com/linfeng-yuan/vllm-ascend/commit/ec69c4bf0c80adae29684f12f4f7a0d44a77a1ea


后续优先模拟 EP8，在相同路由下比较稠密层 TP8 和 TP1。八路均分 2304 时平均每路为 288，新版 256 / 320 切片见上文。若 EP8 的专家内部 TP 为 1，每个 rank 持有主干 48 个、草稿 16 个完整专家，单专家中间宽度仍为 2304。不能再把每个专家按 8 等分后当作同一工作量。

单 DIE 可对同一批 token 回放八个逻辑 rank 的路由，逐层记录各 rank 的命中专家数、本地耗时和最慢 rank。单独列出未测的分发、合并、同步和链路竞争。Yuan 的 [UbMem 窗口][ubmem]需要八个 rank 协同注册，TP8 归约和 EP8 分发的通信语义不同。单 DIE 结果只用于选方向，不作为八卡整步 TPS。

## 下一轮建议按此顺序验证

后续进展见 [PyPTO 和 PTODSL 验证记录](pypto-910.md)。A2/A3 均已离线编译出包含多轮循环和跨核同步的最小 MIX 内核。原生 Ascend C 的后续设备验证见 [P0 到 P3 的分段与单图实测](ep8-screen.md)。

[A3 七步 profile](../results/finalA.breakdown.json) 中主干路由、两次 GMM 和合并分别占 1.966、8.807、1.199 ms，合计 11.972 ms。主干归约 0.699 ms，草稿与交接 3.132 ms，目标尾部及验证 0.832 ms。优先确认跨层融合能省下多少，再投入完整移植。

| 顺序 | 最小实验 | 判断依据 |
|---|---|---|
| P0 | 在 910 原生 Ascend C 中做两层 MIX 循环，对照同一张图中两次独立启动。先做单 DIE，不含跨卡通信 | 固定输入，逐层比较输出。重复回放检查同步、跨层残差和缓冲区复用。报告两种路径的耗时差 |
| P1 | 接入[本地 mHC](../mhc/exact/fast/kernel.asc) 和 [QKV](../qkv/packed.asc)，比较顺序执行与 Vector 收尾、Cube 预取重叠 | 相同搬运量、相同权重轮换，检查下一层输出并记录每层净节省的 µs |
| P2 | 按 EP8 路由回放接入 [W4A8 MoE](../moe/a3_stream.asc)，保留共享专家，比较内联前后 | 分别测 T6 主干、T5 草稿，保留负载倾斜。现有 TP2 专用分块需改为完整专家形状 |
| P3 | 加入注意力、Wo、Router，逐步扩展层组 | 检查 KV 写回、短长图边界和最终 logits。按相同请求测整步均值、P95 与折算 TPS |
| P4 | 有八个实际 rank 时补齐 EP8 分发与结果合并，对比稠密层 TP8 和 TP1 | 含 LM Head、验证、草稿和调度，分别报告引擎 TPS 与按 4.661 折算的 TPS |

若 P0 或 P1 没有稳定收益，先定位屏障等待、重复搬运和分块不均。保留独立的 EP8 MoE 测试，用于判断下一步是否值得扩大融合范围。其中 P0 已做两个相依的 mHC 边界，P1 已接到 Q_B 和 KV 写回，P2 已做带共享专家的完整宽度回放。P3 只跑了短上下文的局部计算图。P4 仍待八个实际 rank。

[pr]: https://github.com/vllm-project/vllm-ascend/pull/27451
[serving]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/docs/ASCENDC_AOT.md#L236-L277
[host]: https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py#L396-L480
[host-moe]: https://github.com/linfeng-yuan/vllm-ascend/blob/2fc94e5c3884358dd86bd8907a4b72ee0dcf17b1/vllm_ascend/models/deepseek_v41/low_latency/moe.py#L97-L125
[dispatch]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/group_compose.py#L139-L174
[loop]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/group_compose.py#L663-L731
[single]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/compose.py
[layer]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/group_compose.py#L301-L594
[w4a]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/w4a.py
[w4b]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/w4b.py
[overlap]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/group_compose.py#L594-L654
[fp4]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/moe/fp4_moe.py#L1609-L1622
[fp8]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/moe/mxfp8_linear.py#L153-L167
[export]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/ascendc/export.py
[build]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/docs/ASCENDC_AOT.md#L1-L49
[cbd]: https://github.com/hicann/cannbot-dsl/blob/d55a646849ac960d05ac3374d7dd74f72a089436/docs/zh/guide/getting-started/environment.md#L1-L14
[triton]: https://github.com/Ascend/triton-ascend/blob/main/docs/en/quick_start.md
[mmad]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0249.html
[caps]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/_internal/capabilities.py#L38-L60
[grid]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/_internal/core_grid.py#L5-L60
[config]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/comm/config.py#L1-L15
[peer]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/w4b.py#L398-L408
[done]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/w4b.py#L664-L679
[ubmem]: https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/comm/ubmem_runtime.py#L170-L221
