# vLLM 0.35 的 TP8 和 TP8 + EP8 分片测试

目标是比较八路尺寸下的完整引擎路径。A3 Ascend910_9382 上只启动 1 或 2 个物理 worker，各自保留一份八路分片。包含 V2 调度、图回放、词表投影、草稿、采样和下一步准备。生成结果只用于路径一致性检查，不能回答八卡真实权重的速度或精度。

每组使用 1214 W4A8 配置、BS=1、40 层 T6、3 层 T5、DSpark K=5。输入长度 128、2048，输出 512，每个长度 3 次，温度 1，种子 77、78、79。合成接受判定的期望每轮产出为 4.661。预热 128 输入、64 输出、贪心。每次对相邻稳态 T6K5 的 `execute_model` 入口取差，去首尾各三步后合并 rank 0 的 311 或 310 个间隔。各组在独立进程下依次运行，微小均值差异需用交错复跑确认。

| 分片布局和变更 | DIE | L128 平均 / P95 ms | L2048 平均 / P95 ms | L128 / L2048 折算 token/s |
|---|---:|---:|---:|---:|
| [EP8 原生](../probes/engine8/native1.jsonl) | 1 | 26.225 / 27.481 | 26.634 / 27.790 | 177.7 / 175.0 |
| [EP8 加专家、Wo、辅助算子和分档图](../probes/engine8/epaux1.jsonl) | 1 | 14.806 / 16.313 | 15.722 / 16.855 | 314.8 / 296.5 |
| [EP8 再加 W8、WKV 分列与 mHC 融合](../probes/engine8/epfull1.jsonl) | 1 | **13.017 / 14.602** | **13.922 / 15.242** | 358.1 / 334.8 |
| [EP8 原生](../probes/engine8/native2.jsonl) | 2 | 27.686 / 28.696 | 28.126 / 29.239 | 168.4 / 165.7 |
| [EP8 + fast-qb](../probes/engine8/qb2.jsonl) | 2 | 23.558 / 24.551 | 23.984 / 25.137 | 197.9 / 194.3 |
| [EP8 再换两组专家](../probes/engine8/stream2.jsonl) | 2 | 18.816 / 19.830 | 19.269 / 20.535 | 247.7 / 241.9 |
| [EP8 再换 Wo](../probes/engine8/wostream2.jsonl) | 2 | 18.097 / 19.129 | 18.532 / 19.755 | 257.6 / 251.5 |
| [EP8 再加元数据、哈希、采样](../probes/engine8/epmeta2.jsonl) | 2 | 16.797 / 17.929 | 17.185 / 18.463 | 277.5 / 271.2 |
| [EP8 再加分档图](../probes/engine8/epdyn2.jsonl) | 2 | **16.092 / 17.257** | **17.184 / 18.483** | 289.6 / 271.2 |
| [纯 TP8 原生](../probes/engine8/tpnative1.jsonl) | 1 | 29.198 / 29.919 | 29.586 / 30.315 | 159.6 / 157.5 |
| [纯 TP8 + fast-qb、Wo、主干与草稿 NZ](../probes/engine8/tpnz1.jsonl) | 1 | 17.066 / 17.377 | 17.436 / 17.693 | 273.1 / 267.3 |
| [纯 TP8 再加辅助算子和分档图](../probes/engine8/tpdyn1.jsonl) | 1 | **15.314 / 15.854** | **16.261 / 16.441** | 304.4 / 286.6 |
| [纯 TP8 再加 W8、WKV 分列与 mHC 融合](../probes/engine8/tpfull1.jsonl) | 1 | **13.337 / 13.958** | **14.313 / 14.488** | 349.5 / 325.7 |
| [纯 TP8 原生](../probes/engine8/tpnative2.jsonl) | 2 | 31.298 / 31.912 | 31.669 / 32.209 | 148.9 / 147.2 |
| [纯 TP8 + fast-qb](../probes/engine8/tpqb2.jsonl) | 2 | 26.871 / 27.554 | 27.226 / 27.961 | 173.5 / 171.2 |
| [纯 TP8 + fast-qb、Wo、主干与草稿 NZ](../probes/engine8/tpnz2.jsonl) | 2 | 18.101 / 18.463 | 18.455 / 18.730 | 257.5 / 252.6 |
| [纯 TP8 再加元数据、哈希、采样](../probes/engine8/tpmeta2.jsonl) | 2 | 16.772 / 17.012 | 17.083 / 17.273 | 277.9 / 272.9 |
| [纯 TP8 再加分档图](../probes/engine8/tpdyn2.jsonl) | 2 | **16.037 / 16.685** | **16.984 / 17.181** | 290.6 / 274.4 |

两种布局分别在相同 DIE 数内核对完整预热及 6 个输出序列的 SHA-256，各候选与对应原生组 7/7 相同。合成平均产出实测约 4.675、4.684，折算速度统一使用 `4661 / step_ms`。另一次 [EP8 + fast-qb 独立复测](../probes/engine8/qb2trace.jsonl) 为 23.470 / 23.931 ms。所有设备时间线均在各自正式计时结束后另外采集。图外的 CPU 提交与设备执行可能重叠。

改用与八卡脚本共享的配置入口，双 DIE 独立复跑 [fast-qb-wo-stream-aux-ep](../probes/engine8/epaux2.jsonl) 得到 16.001 / 17.062 ms，[fast-qb-wo-nz-draft-aux](../probes/engine8/tpauxnamed2.jsonl) 得到 16.220 / 17.225 ms。两组分别与同布局原生组核对，均为 7/7。两种布局在两轮中的名次互换。两路 EP8 没有八路最慢 rank 的等待时间，TP8 也没有完整的通信成本，应以完整八路结果决定取舍。

在 EP8 aux 中[单独打开共享专家多流](../probes/engine8/epshared2.jsonl)，双 DIE 的平均步长为 16.024 / 17.041 ms，P95 为 17.487 / 18.766 ms。对照同配置关闭时的 16.001 / 17.062 ms，两个长度的差异方向相反。运行命令加 `--shared-stream` 即可启用。多流存在交叠，不使用串行阶段解析器推断独占耗时。

## 共享专家的两次 W8A8 投影

对比同一组 aux 配置。每次启用 [共享投影](../runner/share8.py) 只替换所有 43 层的上、下投影，保留模型的动态量化、反量化、SwiGLU 和加法。每层先对 T5 和 T6 独立检查 INT32 上投影、INT8 激活、FP32 激活尺度和 BF16 下投影。当前用单流，CANN 原生路径继续处理其他尺寸。预排布的权重额外占约 0.177 GiB/rank。自研投影通过 [OpCommand](../qkv/share8_binding.cpp) 与 torch_npu 排队。

| A3 双 DIE，512 token | L128 mean / P95 ms | L2048 mean / P95 ms | L128 / L2048 折算 token/s | 短请求主干专家区间 ms |
|---|---:|---:|---:|---:|
| [EP8 aux](../probes/engine8/epaux2.jsonl) | 16.001 / 17.167 | 17.062 / 18.485 | 291.3 / 273.2 | 4.734 |
| [EP8 aux 加 W8](../probes/engine8/eps8a2.jsonl) | 15.770 / 16.995 | 16.728 / 18.123 | 295.6 / 278.6 | [4.420](../probes/engine8/eps8a2kernels.csv) |
| [EP8 W8 命名配置复测](../probes/engine8/epw8v2.jsonl) | 15.663 / 17.061 | 16.737 / 18.057 | 297.6 / 278.5 | [4.386](../probes/engine8/epw8v2kernels.csv) |
| [纯 TP8 aux](../probes/engine8/tpauxnamed2.jsonl) | 16.220 / 16.735 | 17.225 / 17.404 | 287.4 / 270.6 | 4.949 |
| [纯 TP8 aux 加 W8](../probes/engine8/tps8a2.jsonl) | 15.650 / 16.250 | 16.764 / 16.956 | 297.8 / 278.0 | [4.447](../probes/engine8/tps8a2kernels.csv) |
| [纯 TP8 W8 命名配置复测](../probes/engine8/tpw8v2.jsonl) | 15.657 / 16.283 | 16.602 / 16.785 | 297.7 / 280.8 | [4.387](../probes/engine8/tpw8v2kernels.csv) |

每种布局先用原 aux 配置加 `--share 1,1`，再用对应的 W8 命名配置复测。四次均在两个 rank 上捕获 43 层，每轮设备时间线各有 43 次上投影和 43 次下投影，分别与本布局原生组 7/7 个输出摘要一致。主干专家区间为 L128 的独立 64 token 设备采样。实际增益仍需真实八卡复核。

## Engram 分列与 mHC 投影融合

这里从同布局 W8 命名组继续。两个物理分片，正式请求均为 512 输出。区间列来自单独的 64 输出设备采样，累计两个 Engram 边界。所有行均与同布局原生组匹配 7 个 dummy 输出摘要。

| 路径 | L128 mean / P95 ms | L2048 mean / P95 ms | 折算 token/s | L128 Engram 区间 ms |
|---|---:|---:|---:|---:|
| EP8 W8 | 15.663 / 17.061 | 16.737 / 18.057 | 297.6 / 278.5 | 0.605 |
| [再加 WKV 分列](../probes/engine8/epwkv2.jsonl) | 15.266 / 16.483 | 16.285 / 17.601 | 305.3 / 286.2 | [0.227](../probes/engine8/epwkv2kernels.csv) |
| [再加两种 mHC 融合](../probes/engine8/epb2.jsonl) | **14.360 / 15.725** | **15.428 / 16.713** | 324.6 / 302.1 | [0.222](../probes/engine8/epb2kernels.csv) |
| 纯 TP8 W8 | 15.657 / 16.283 | 16.602 / 16.785 | 297.7 / 280.8 | 0.604 |
| [再加 WKV 分列](../probes/engine8/tpwkv2.jsonl) | 15.193 / 15.799 | 16.220 / 16.407 | 306.8 / 287.4 | [0.233](../probes/engine8/tpwkv2kernels.csv) |
| [再加两种 mHC 融合](../probes/engine8/tpb2.jsonl) | **14.375 / 14.972** | **15.305 / 15.487** | 324.2 / 304.6 | [0.233](../probes/engine8/tpb2kernels.csv) |

[Engram WKV](../runner/engram_tp8.py) 保留原始 K=6144，把 25,600 个 BF16 输出通道按 16 列分块。直接按连续 3,200 列切分会改变部分点积的舍入结果。新方案在启动时通过 96 个位置的抵消测试估计各列使用的 K 累加顺序，按[测得的顺序分配输出列](../runner/wkv_layout.py)。这台 A3 上选择了 3,712 列。每个 rank 的前 20 段各有 176 列，其中有效列 160。AllGather 后在一次转置中去除填充，原始通道顺序保持不变。预填充大尺寸仍走原投影。

每个分片用实际加载的权重和三组输入，在本地重算八份、重排并逐值对照原始输出。裁剪运行时只有两个真实参与方，缺失的六份列会重复填充。真实八卡脚本还会核对各 rank 的映射一致，并重复验证两层实际通信后的结果。抽样比对只覆盖测试输入。八卡需独立测试通信代价和真实生成一致性。

[新接入的 mHC 路径](../runner/boundary910.py) 通过 [torch_npu OpCommand](../qkv/boundary_binding.cpp) 提交两种已有的 Ascend C MIX 内核。每层在捕图前用两个幅度的输入逐值对照原 mHC 的五项输出及后续投影。每个候选相对 W8 新增约 0.085 GiB/rank 的 WKV 分列权重及约 0.489 GiB/rank 的预排布投影。

- [lx_roll](../probes/w4a8/mix.asc) 复用 mHC 归一化后的 BF16 向量，量化并与提前搬入的 Q_A/KV 权重相乘。投影与 Sinkhorn 收尾交叠。跳过每个模型的首层和 Engram 的两处边界，主干 37 次、草稿 2 次。
- [lxr_ffn_gate](../probes/w4a8/gate.asc) 用同一类重叠产生 FP32 门控分数。主干 40 次、草稿 3 次。保留原生 Top-K 和实际路由。
- L128 每步设备记录从 1,430 变成 1,309。mHC 区间包含两个融合核的全部时间，QA、KV 和门控分数不再重复计入别的区间。两个布局的 88 次 AllReduce 仍独立执行。相邻层间还没有合并为 Yuan 的 Track F。

按下文相同的设备位置中位数口径，EP8 这次为多层组 9.568 ms、两次词表头 0.413 ms、其余 2.671 ms，共 12.651 ms。纯 TP8 分别为 9.938、0.420、2.757 ms，共 13.115 ms。融合跨越了部分原本可分开的算子，按整个调用归类。EP8 的多层组内，主干路由和共享专家约 3.874 ms，已高于 [Yuan 八卡 AOT](https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/docs/ASCENDC_AOT.md#L151-L277) 的 9 个多层组之和 2.909 ms。量化、设备和通信方式都不同。

### 单 DIE 拒绝采样复测

移除合成接受长度设置。保留真实的拒绝采样计算，输入仍是裁剪模型的 dummy logits。测试时仅有一份逻辑分片，归约直接返回本地值，收集操作重复本地张量。两个长度的合并稳态样本在 EP8 中为 253 和 248，纯 TP8 为 253 和 254。各自预热和六个生成结果与同布局基线逐一匹配，六组请求的接受计数也相同。

| 单分片 | L128 mean / P95 ms | L2048 mean / P95 ms | 固定 4.661 折算 token/s | 实际每轮产出 |
|---|---:|---:|---:|---:|
| [EP8 原生](../probes/engine8/eprej1.jsonl) | 26.134 / 27.379 | 26.533 / 27.802 | 178.4 / 175.7 | 5.690 / 5.782 |
| [EP8 融合与分列](../probes/engine8/epbrej1.jsonl) | 12.719 / 13.921 | 13.710 / 14.905 | 366.5 / 340.0 | 5.690 / 5.782 |
| [纯 TP8 原生](../probes/engine8/tprej1.jsonl) | 30.369 / 31.046 | 30.769 / 31.349 | 153.5 / 151.5 | 5.684 / 5.665 |
| [纯 TP8 融合与分列](../probes/engine8/tpbrej1.jsonl) | 13.445 / 14.025 | 14.395 / 14.563 | 346.7 / 323.8 | 5.684 / 5.665 |

L128 的独立时间线中，[EP8](../probes/engine8/epbrej1kernels.csv) 有 11 个完整窗口，[纯 TP8](../probes/engine8/tpbrej1kernels.csv) 有 12 个。两者每步均为 1,210 条记录，39 次 `lx_roll`，43 次 `lxr_ffn_gate`。这组可以验证融合和采样实现共同工作。接受率受 dummy 权重影响，不能用于预测真实任务。

## 哪些计算相同

- [分片逻辑](../probes/engine8/shard910.py)仅允许 `load_format=dummy`。服务配置起初使用实际 1 或 2 个进程，建组后分别设置 TP 和专家构造时的逻辑宽度，选择 AllGather 通信策略。实际进程组维持原大小。没有把同一份权重复用到 43 个层。核对每个 rank 的 86 个独立 W1/W2 数据地址、权重形状、EP 归属与图内归约次数。
- EP8 中，主干每个 rank 保留 48 个、草稿 16 个完整路由专家，W2 K 为 2304。纯 TP8 中，主干、草稿保留全部 384、128 个专家，每个专家的中间通道为 288，W2 物理 K 补至 320。每个 rank 的稠密和共享专家均为 TP8 尺寸。Engram 与基准相同地使用 CPU 卸载，但只保留 8192 词桶配置。
- 单 DIE 只保留本地部分和。双 DIE 使用真实 HCCL 两路求和，T6 和 T5 分别有 81 和 7 次 5120 维归约，包含嵌入。需要完整宽度的拼接操作重复已有分片。输出缺少其余 rank 的贡献，实际路由、传输和等待无法恢复。双减单的差额包括同步、计算、路由和 CPU 开销。
- [双 DIE 43 层局部图](ep8-worker.md)单独使用固定路由和更激进的短上下文实验，只执行 86 次两路归约，省去引擎交接、Engram、词表和采样。该图的 12.857 ms 与 [TP8 单 DIE 局部图](tp8-nz-draft.md)的 8.869 ms 均不能替代上表。

## 设备时间线

每列均为独立 L128 输入、64 输出的 Level0 rank 0 时间线，含 14 个完整设备周期。按连续两次主干 L0 注意力的起点分段，前后跨步部分在周期内各出现一次。下列起点间隔含可见间隙。主干行仅计 40 层，草稿另计。查看完整算子列表可用下文的 `--out`。

| 阶段，ms | [EP8 原生](../probes/engine8/native2tracekernels.csv) | [TP8 原生](../probes/engine8/tpnative2tracekernels.csv) | [EP8 + QB](../probes/engine8/qb2tracekernels.csv) | [EP8 + QB、专家、Wo](../probes/engine8/wostream2kernels.csv) | [TP8 + QB、Wo、NZ](../probes/engine8/tpnz2kernels.csv) | [TP8 再加辅助算子](../probes/engine8/tpmeta2kernels.csv) | [EP8 加辅助与分档图](../probes/engine8/epdyn2kernels.csv) | [TP8 加辅助与分档图](../probes/engine8/tpdyn2kernels.csv) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mHC | 3.905 | 3.987 | 1.777 | 1.562 | 1.597 | 1.602 | 1.565 | 1.572 |
| QKV与Q_B | 2.664 | 2.717 | 1.655 | 1.648 | 1.646 | 1.651 | 1.649 | 1.644 |
| 索引与压缩KV | 1.326 | 1.377 | 1.259 | 1.246 | 1.302 | 1.090 | 0.344 | 0.357 |
| SMLA | 1.242 | 1.142 | 1.164 | 1.094 | 1.166 | 1.142 | 1.113 | 1.140 |
| 逆旋转与Wo | 1.823 | 1.785 | 1.753 | 1.131 | 1.122 | 1.133 | 1.098 | 1.159 |
| 注意力归约 | 0.364 | 0.383 | 0.392 | 0.476 | 0.404 | 0.430 | 0.397 | 0.333 |
| 门控与Top-K | 0.791 | 0.869 | 0.790 | 0.795 | 0.802 | 0.790 | 0.789 | 0.776 |
| 路由和共享专家 | 9.128 | 11.711 | 9.098 | 4.890 | 4.965 | 4.976 | 4.870 | 4.948 |
| FFN归约 | 0.483 | 0.833 | 0.517 | 0.521 | 0.336 | 0.319 | 0.524 | 0.305 |
| Engram边界 | 0.598 | 0.618 | 0.605 | 0.602 | 0.607 | 0.605 | 0.604 | 0.604 |
| 目标层尾至投影 | 0.261 | 0.263 | 0.243 | 0.243 | 0.245 | 0.248 | 0.241 | 0.244 |
| 目标词表收集 | 0.065 | 0.066 | 0.068 | 0.062 | 0.062 | 0.063 | 0.063 | 0.062 |
| 验证 | 0.207 | 0.210 | 0.216 | 0.207 | 0.207 | 0.148 | 0.143 | 0.149 |
| 草稿输入 | 0.676 | 0.670 | 0.529 | 0.540 | 0.539 | 0.377 | 0.364 | 0.372 |
| 草稿三层 | 1.478 | 1.639 | 1.259 | 0.905 | 0.924 | 0.916 | 0.896 | 0.923 |
| 草稿层尾至投影 | 0.206 | 0.209 | 0.208 | 0.209 | 0.208 | 0.211 | 0.209 | 0.211 |
| 草稿词表收集 | 0.065 | 0.062 | 0.064 | 0.064 | 0.072 | 0.067 | 0.059 | 0.065 |
| 草稿采样 | 0.702 | 0.707 | 0.697 | 0.704 | 0.705 | 0.407 | 0.413 | 0.409 |
| 下轮准备 | 1.701 | 1.698 | 1.201 | 1.196 | 1.214 | 0.451 | 0.445 | 0.450 |
| 合计 | 27.685 | 30.946 | 23.493 | 18.095 | 18.123 | 16.624 | 15.786 | 15.722 |

独立复测的 [EP8 原生](../probes/engine8/native2trace.jsonl)与[纯 TP8 原生](../probes/engine8/tpnative2trace.jsonl)正式计时分别为 27.642 / 28.091 和 31.127 / 31.496 ms。L128 的设备周期相差 3.261 ms，其中主干专家区间相差 2.583 ms，FFN 归约区间相差 0.350 ms，草稿三层相差 0.162 ms。纯 TP8 原生 W2 使用 K=320，EP8 原生 W2 使用 K=2304。两种布局每个分片命中的专家数量与计算形状也不同。

原生序列有 86 次 HcPre 和 86 次 HcPost。QKV 阶段覆盖从激活动态量化到两处部分旋转与 KV 写回。融合序列保留 4 次 HcPre 与 4 次 HcPost。两种序列均以每层的 SMLA 为定位点，在 Engram 处、词表处使用独立的边界。不同序列的启动间隙与调度依赖也会发生变化。

辅助算子由 [meta910](../runner/meta910.py) 把原生 SMLA、QLI 和 QSLI 元数据做成长度查表，[engram910](../runner/engram910.py) 计算两层哈希，[scan910](../runner/scan910.py) 优化 1024 元素的保护性前缀和。TP8 两路额外 PyTorch 分配约 0.219 GiB/rank。单独的校验运行启用每次 eager 调用的元数据和哈希核对，有 CPU 同步，未计入性能对比。不加分档图时，独立的设备 trace 每周期有 10 次计划查表、1 次 Engram 哈希、5 次草稿采样和 1 次目标采样收尾。

[分档图](../runner/dynamic910.py)依据 CPU 已有的长度上界选择一次 T6 回放。上界 ≤512 时跳过 C1 和 C2 的排序，513 至 1025 时仅跳过 C2，继续生成全部缓存，之后自动使用完整图。L128 生成 512 token 会经过前两档。独立 64 token 采样仍在第一档，每周期有 6 次计划查表和 2 次可见索引生成，双分片从 1507 降到 1424 条设备记录。EP8 的主干索引与压缩 KV 区间从 1.069 降至 0.344 ms。L2048 正式测试全程使用完整图。两路实测数据相近，难以据此确定完整八卡的首选并行方式。

对照 [Yuan 的 Track F 分组](https://github.com/linfeng-yuan/vllm-ascend/blob/bfbb08575e75e717da179ca889144da49bbbb918/vllm_ascend/models/deepseek_v41/low_latency/fused_layer.py#L430-L535)与[设备报告](https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/docs/ASCENDC_AOT.md#L236-L277)，先按算子位置分别取设备时长中位数，再求和。仅在序列相同且识别到阶段边界时做此映射。下表没有加入前表中的空隙，求和也不保证等于设备周期。

| 设备执行时间，ms | EP8 + QB | EP8 + QB、专家、Wo | TP8 + QB、Wo、NZ | TP8 再加辅助算子 | EP8 加辅助与分档图 | TP8 加辅助与分档图 | Yuan AOT 自测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 个主干组和 1 个草稿组的近似范围 | 15.671 | 10.824 | 11.129 | 11.122 | 10.691 | 10.970 | 2.909 |
| 层尾到词表投影，两次 | 0.409 | 0.410 | 0.412 | 0.418 | 0.411 | 0.418 | 0.097 |
| 其余 | 5.689 | 5.448 | 5.576 | 4.075 | 3.263 | 3.340 | 0.588 |
| 合计 | 21.769 | 16.681 | 17.116 | 15.615 | 14.365 | 14.729 | **3.595** |
| 设备记录条数 | 1766 | 1508 | 1508 | 1507 | 1424 | 1424 | 49 |

按逻辑层号，从主干 2、8、14、20、24、28、32、36 的注意力起点到下一组 QKV 前，13 和 39 到 HcPost 前，另加草稿首个 QKV 到末层 HcPost 前。组首前处理、主干 0 和 1、Engram、验证、采样等均有部分留在组外。两次词表区间从 HcPost 到投影完成。边界为近似映射。Yuan 使用 8×950DT、MXFP8/FP4、专用多层核、真实拒绝判定，按 Markov 切窗。硬件、分片数、算法、负载和统计窗口均有差异，不能据此估计单个算子的硬件倍率。

## 分页注意力和双量化

基于上述 mHC 和 Engram 分列配置继续。下表均为八路尺寸，双 DIE 保留两路实际通信和合成接受判定。主表来自正式的 512 输出请求。表内各候选都用本布局原生组核对了 7 个输出摘要和 6 组接受计数。

| A3 双 DIE | L128 平均 / P95 ms | L2048 平均 / P95 ms | L128 / L2048 折算 token/s |
|---|---:|---:|---:|
| [EP8 分列和融合](../probes/engine8/epb2.jsonl) | 14.360 / 15.725 | 15.428 / 16.713 | 324.6 / 302.1 |
| [EP8 加分页注意力](../probes/engine8/eppg2.jsonl) | 13.137 / 14.903 | 15.040 / 16.339 | 354.8 / 309.9 |
| [TP8 分列和融合复跑](../probes/engine8/tpfull2.jsonl) | 14.390 / 14.908 | 15.453 / 15.610 | 323.9 / 301.6 |
| [TP8 加双量化](../probes/engine8/tpdual2.jsonl) | 14.178 / 14.732 | 15.052 / 15.232 | 328.8 / 309.7 |
| [TP8 双量化与 5 层 SWA](../probes/engine8/tppd2.jsonl) | 14.039 / 14.586 | 14.922 / 15.106 | 332.0 / 312.4 |
| [TP8 双量化再加 C1 和 C2](../probes/engine8/tpfx2.jsonl) | 13.175 / 14.136 | 14.892 / 15.077 | 353.8 / 313.0 |
| [TP8 分页注意力，未开双量化](../probes/engine8/tppg2.jsonl) | 13.175 / 14.120 | 15.014 / 15.163 | 353.8 / 310.5 |
| [TP8 双量化和分页注意力复跑](../probes/engine8/tpdq2.jsonl) | 13.161 / 14.105 | 14.836 / 15.030 | 354.1 / 314.2 |

EP8 与 TP8 双量化的短输入平均只差 0.024 ms。长输入中 TP8 少 0.204 ms，且 P95 较低。两组 TP8 分页的差值仅 0.013 / 0.178 ms，双量化在短输入尚无稳定收益。EP8 各 rank 的路由负载与真实模型有差异，八卡需要独立验证。单 DIE 的 [TP8 双量化](../probes/engine8/tpdual1.jsonl) 和[只换 5 层 SWA](../probes/engine8/tppage1.jsonl) 对照分别为 13.253 / 14.203 和 13.034 / 14.060 ms。

| A3 单 DIE，EP8，原生拒绝采样和 dummy logits | L128 平均 / P95 ms | L2048 平均 / P95 ms | L128 / L2048 折算 token/s |
|---|---:|---:|---:|
| [分列与融合](../probes/engine8/epbrej1.jsonl) | 12.719 / 13.921 | 13.710 / 14.905 | 366.5 / 340.0 |
| [只换 5 层 SWA](../probes/engine8/eppr1.jsonl) | 12.524 / 13.725 | 13.493 / 14.703 | 372.2 / 345.4 |
| [再加 C1 和 C2](../probes/engine8/epfxr1.jsonl) | 11.610 / 13.082 | 13.561 / 14.747 | 401.5 / 343.7 |
| [命名配置复跑](../probes/engine8/eppgrej1.jsonl) | 11.785 / 13.279 | 13.744 / 14.945 | 395.5 / 339.1 |

单 DIE 的短输入改善可复现，长输入差值在两次测量中改变符号。该测试保留拒绝采样计算，但没有真实路由、八路通信和实际有效输出。首测通过独立算子对照，命名配置额外验证了加载后的每层注意力 sink。

单 DIE 的[纯 TP8 双量化与分页](../probes/engine8/tpdqrej1.jsonl)也使用原生拒绝采样。相对[融合分列组](../probes/engine8/tpbrej1.jsonl)，短输入从 13.445 降至 12.027 ms，长输入从 14.395 降至 13.831 ms，折算 387.6 / 337.0 token/s。与同布局原生组的 7 个输出摘要和 6 组接受计数一致。该组运行期间另有低优先级 CPU 编译，没有其他 NPU 测试并发。

[分页内核](../runner/paged910.py)在图内从设备 seq_lens 和块表取数，保留各层实际页面跨度。T6 对每行只读当前可见的 128 行，T5 非因果窗口含最多 133 行。主干两处及草稿三处纯窗口层使用 [SWA](../probes/w4a8/shortkv.asc)。短请求额外启用 [C1、C2](../probes/w4a8/paged_prefix.h)，每个 Cube 处理 1 行的 8 个本地头，两个 Vector 核分担 softmax 和输出。压缩键不超过 320 行时在 L1 复用整份 KV，超过时按 256 个通道分块，先用 QK 最后读入的一半做 PV。可见压缩键超过 512 时按原生顺序筛选与读取，分档上界由 [dynamic910](../runner/dynamic910.py) 决定。

[独立逐值检查](../probes/engine8/pagedcheck.jsonl)使用打乱的物理页、不同页面跨度及 4 种查询幅度，每种形状 192 次直接运行和 68 次图回放。计入回放原生与直接原生对照，共检查 30,900,224 个 BF16 元素。T6 的 C1、C2、SWA 及 T5 SWA 分别由 31.35、29.90、27.79、72.31 降到 12.85、12.05、10.68、10.26 µs。每次回放 32 次算子，去掉前 4 轮，取后 64 轮每次算子的中位数。命名配置还在每个 rank 以 43 层实际加载的 sink、随机 Q/KV 和 4 种长度逐值比较 4,177,920 项。任一层失败终止该组。

[双量化](../runner/boundary910.py)只用于 TP8 K=320。在每层主干 FFN 门控核产生 mHC 归一化输出时，为路由 W4A8 和共享 W8A8 分别生成各自的量化输入与尺度。两个消费者都核对 BF16 张量地址、形状和图捕获状态。启动时逐层比较两套数值，保留原生 Top-K、路由和 T5 代码。短请求中 40 个主干门控变为 `lx_dual_gate`，3 个草稿门控不变，设备记录数每周期从 1,309 降为 1,229。

| 独立 64 输出采样，14 个设备周期 | 主干注意力 ms | 索引和压缩 KV ms | 主干专家区间 ms | 设备周期 ms |
|---|---:|---:|---:|---:|
| [EP8 L128](../probes/engine8/eppg2kernels.csv) | 0.459 | 0.346 | 4.189 | 12.739 |
| [EP8 L2048](../probes/engine8/eppg2Lkernels.csv) | 1.392 | 1.240 | 4.277 | 14.871 |
| [TP8 双量化 L128](../probes/engine8/tpdq2kernels.csv) | 0.487 | 0.354 | 4.048 | 12.796 |
| [TP8 双量化 L2048](../probes/engine8/tpdq2Lkernels.csv) | 1.384 | 1.258 | 4.172 | 14.872 |

每个长输入周期保留 38 个原生稀疏注意力、5 个分页 SWA。长输入相对短输入的设备周期增量中，约 86% 到 87% 位于主干注意力和索引与压缩 KV 两个区间。按上述 Yuan 的近似分组重新统计 L128，EP8 的 Track F、MIX、其余位置分别为 8.313、0.407、2.660 ms，TP8 双量化对应 8.710、0.414、2.727 ms。

## 双 DIE 拒绝采样复测

关闭合成接受判定，保留拒绝采样和两个 rank 的实际通信。其余六个分片的贡献仍由本地结果模拟。下表的每对耗时为稳态均值与 P95。EP8 两个输入长度分别保留 252、251 个间隔，纯 TP8 分别保留 247、252 个。两个布局的原生输出不同，只在相同布局内比较。每个候选的预热与六个生成序列哈希、六次接受计数都与本组原生配置一致。

| 配置 | L128 平均 / P95 ms | L2048 平均 / P95 ms | L128 / L2048 折算 token/s | 设备时间线 |
|---|---:|---:|---:|---|
| [native-ep](../probes/engine8/eprej2.jsonl) | 27.890 / 29.133 | 28.318 / 29.342 | 167.1 / 164.6 | [短](../probes/engine8/eprej2kernels.csv) · [长](../probes/engine8/eprej2Lkernels.csv) |
| [fast-qb-ep](../probes/engine8/epqbrej2.jsonl) | 23.447 / 24.679 | 23.869 / 24.930 | 198.8 / 195.3 | [短](../probes/engine8/epqbrej2kernels.csv) · [长](../probes/engine8/epqbrej2Lkernels.csv) |
| [fast-qb-wo-paged-ep](../probes/engine8/eppgrej2.jsonl) | **13.242 / 14.828** | **15.245 / 16.218** | 352.0 / 305.7 | [短](../probes/engine8/eppgrej2kernels.csv) · [长](../probes/engine8/eppgrej2Lkernels.csv) |
| [native](../probes/engine8/tprej2.jsonl) | 31.405 / 32.037 | 31.812 / 32.466 | 148.4 / 146.5 | [短](../probes/engine8/tprej2kernels.csv) · [长](../probes/engine8/tprej2Lkernels.csv) |
| [fast-qb](../probes/engine8/tpqbrej2.jsonl) | 26.953 / 27.783 | 27.389 / 28.025 | 172.9 / 170.2 | [短](../probes/engine8/tpqbrej2kernels.csv) · [长](../probes/engine8/tpqbrej2Lkernels.csv) |
| [fast-qb-wo-paged-dq](../probes/engine8/tpdqrej2.jsonl) | **13.213 / 14.167** | **14.927 / 15.097** | 352.8 / 312.3 | [短](../probes/engine8/tpdqrej2kernels.csv) · [长](../probes/engine8/tpdqrej2Lkernels.csv) |

相对 fast-qb 系列，整套后续改动在 EP8 省下 10.205 / 8.624 ms，在纯 TP8 省下 13.740 / 12.462 ms。两种最终配置分别比合成接受判定时多 0.105 / 0.205 和 0.052 / 0.091 ms。两次测量的生成序列和步数也有变化。部分原生组运行时，主机有低优先级的独立编译任务。不能把小幅差值直接解读为拒绝采样的独占开销。

本组 dummy logits 的平均产出约 5.69 到 5.79，表中仍按 4.661 折算。八路实测要重新核对真实路由、最慢 rank 等待、采样结果与精度。

## 索引稀疏注意力

完整可见前缀仍使用分页核。长上下文沿用模型的 Top-K、压缩层映射、索引排序和有效长度。新增的 [Ascend C 搬运核](../probes/w4a8/prefix_gather.h)为每个查询分配 6 个向量核，在独立工作区按页表取出至多 512 行 BF16。随后 [MIX 核](../probes/w4a8/paged_prefix.h)计算窗口、稀疏前缀及 sink 的联合注意力。每次调用的临时工作区为 3 MiB。遇到相邻键跨物理页的情况，需要复现 CANN 成对搬运时的物理地址顺序。最初总按逻辑顺序读，使用乱序物理页和带 -1 尾部的输入时能复现少量 BF16 末位差异。

修正后，独立验证覆盖 C1、C2，页表容量 1152、8192、16384，单页步长 65536 和 73856，含零个有效键、半满、全满及窗口跨页。每组 192 个 eager 样本和 136 次图回放检查，共 68,419,584 个 BF16 输出与 CANN 逐值一致，其中图回放同时检查原生和自研输出。计时仅取选满 512 项的 64 次交错采集，每次回放 32 个调用。容量 8192 时，[每次调用的中位数](../probes/engine8/sparsecheck.jsonl)在 C1 为 36.665 → 22.525 µs，C2 为 36.848 → 22.472 µs，后者均包含索引搬运。真实图还有前后算子和其他显存访问。

| 双 DIE，原生拒绝采样 | L128 平均 / P95 ms | L2048 平均 / P95 ms | 折算 token/s | L2048 设备主干注意力 ms |
|---|---:|---:|---:|---:|
| [EP8 分页](../probes/engine8/eppgrej2.jsonl) | 13.242 / 14.828 | 15.245 / 16.218 | 352.0 / 305.7 | [1.390](../probes/engine8/eppgrej2Lkernels.csv) |
| [EP8 加稀疏](../probes/engine8/epsprej2.jsonl) | **13.041 / 14.350** | **14.633 / 15.539** | 357.4 / 318.5 | [1.150](../probes/engine8/epsprej2Lkernels.csv) |
| [TP8 分页与双量化](../probes/engine8/tpdqrej2.jsonl) | 13.213 / 14.167 | 14.927 / 15.097 | 352.8 / 312.3 | [1.358](../probes/engine8/tpdqrej2Lkernels.csv) |
| [TP8 双量化加稀疏](../probes/engine8/tpsprej2.jsonl) | **13.114 / 13.876** | **14.428 / 14.634** | 355.4 / 323.0 | [1.140](../probes/engine8/tpsprej2Lkernels.csv) |

两组稀疏候选各自通过本布局的 7 个输出哈希和 6 组接受计数检查。L2048 独立设备采样中每周期 38 次稀疏搬运和 38 次压缩层注意力，加上 5 次窗口注意力。算入搬运后，主干注意力区间分别缩短 0.240 和 0.217 ms。正式 512 输出的平均 step 分别缩短 0.612 和 0.498 ms，其他区间也存在波动。L128 的 64 输出采样全程使用可见前缀，正式计时的 512 输出在生成途中会切入稀疏图。

## 逆旋转和共享专家加法融合

两个增量均沿用上节的分页和稀疏选择。平台为 A3，模型按八路尺寸裁剪，40 层主干和 3 层草稿各有独立 dummy 权重。每个物理分片持有一份权重。单 DIE 无 HCCL，双 DIE 保留两个 rank 的实际通信，无法还原八路计算结果和路由分布。计时使用原生拒绝采样、每个长度 3 个请求、每个请求输出 512 个 token。折算列按 4661 除以平均毫秒数计算，仅便于控制接受长度。

| 物理分片 | 布局和新增配置 | L128 平均 / P95 ms | L2048 平均 / P95 ms | 折算 token/s |
|---|---|---:|---:|---:|
| 2 | [EP8 逆旋转](../probes/engine8/eprotrej2.jsonl) | 12.897 / 14.335 | **14.468** / 15.354 | 361.4 / 322.2 |
| 2 | [EP8 再加共享加法](../probes/engine8/epaddrej2.jsonl) | **12.707** / 14.112 | 14.482 / 15.443 | 366.8 / 321.8 |
| 2 | [TP8 双量化和逆旋转](../probes/engine8/tprotrej2.jsonl) | 12.957 / 13.706 | 14.335 / 14.520 | 359.7 / 325.2 |
| 2 | [TP8 再加共享加法](../probes/engine8/tpaddrej2.jsonl) | **12.698** / 13.521 | **14.239** / 14.410 | 367.1 / 327.3 |
| 1 | [EP8 两项融合](../probes/engine8/epaddrej1.jsonl) | 11.399 / 12.731 | 12.909 / 14.044 | 408.9 / 361.1 |
| 1 | [TP8 双量化和两项融合](../probes/engine8/tpaddrej1.jsonl) | 11.651 / 12.501 | 13.341 / 13.455 | 400.1 / 349.4 |

六组各自与同一物理分片数、同布局的原生组配对。每组的预热与 6 个请求共 7 个输出哈希、6 份拒绝采样计数都匹配。TP8 使用 K=320。双 DIE 的短输入两组全开结果仅差 0.009 ms，EP8 长输入增加共享加法融合后慢了 0.014 ms。现有样本不足以据此认定某一组更快。

1. [注意力输出](../probes/w4a8/paged_prefix.h)在写回前对最后 64 维做逆旋转。保留原始 BF16 舍入，再以 FP32 计算旋转。捕获时检查与注意力输出对应的地址、布局和旋转表，避免在后继算子中二次旋转。[独立对照](../probes/engine8/inversecheck.jsonl)在 T6 和 T5、窗口、前缀和稀疏路径共核对 99,319,808 个 BF16 元素。
2. [共享专家下投影](../probes/w4a8/sharegen.py)在等待 W8A8 计算时读入本地路由输出。保留共享输出的 BF16 舍入，再加路由输出。使用 [worker 检查](../runner/share8.py)约束加法的顺序、缩放和归约位置，保持跨卡归约。[独立测试](../probes/engine8/addcheck.jsonl)含两种分块和 T6、T5，22,077,440 个 BF16 元素逐值一致。所用 96 列分块在 T6 的两步合计中位数从 11.698 降至 10.171 µs，在 T5 从 11.295 降至 10.378 µs。
3. 两项各移除每步 43 条独立设备记录。双 DIE 短输入的 [EP8](../probes/engine8/epaddrej2kernels.csv) 和 [TP8](../probes/engine8/tpaddrej2kernels.csv) 各为 1,223 和 1,143 条，长输入各为 1,344 和 1,264 条。两条路径都保留 88 次两路 AllReduce。另见[和 950DT 按位置比较](why-4ms.md#按同一组边界比较)。

### 从干净目录编译后复测

按部署构建清单准备新的目录，从源码编译全部扩展，再运行相同的双 DIE 拒绝采样请求，不追加 Level0 采集。首次测量的 Level0 也在正式计时结束后单独运行。两轮各自保留，不合并挑选最快的请求。

| 布局 | L128 平均 / P95 ms | L2048 平均 / P95 ms | 折算 token/s | 相对首次平均变化 ms |
|---|---:|---:|---:|---:|
| [EP8，含共享加法](../probes/engine8/epaddrepeat2.jsonl) | 12.652 / 14.071 | 14.348 / 15.241 | 368.4 / 324.9 | −0.054 / −0.134 |
| [TP8，双量化及共享加法](../probes/engine8/tpaddrepeat2.jsonl) | 12.437 / 13.382 | 14.081 / 14.284 | 374.8 / 331.0 | −0.260 / −0.158 |

两组的 7 个输出哈希和 6 份接受计数分别与相同布局的首次全开组、原生组一致。两轮之间存在约 0.05 至 0.26 ms 的变化。不能把这次波动当作新优化带来的收益。这一复测在已有 0.35 环境内执行了镜像构建所用的编译步骤，仍需在目标机验证 Docker、真实权重和八路通信。

## 主干 W1 和草稿偏置

沿用 TP8 K=320、原生拒绝采样和双量化，额外实验可选 [L0A 复用与草稿采样偏置合并](tp8-t6-draft-probe.md)。双 DIE 重新编译后，128 / 2048 输入的平均 step 为 12.276 / 13.650 ms。两个开关独立于八卡测试组。

## 复跑与复核

在 [A3 环境](reproduce.md)中准备清单中的 1214 元数据后，按实际分配设置 `DIES`。以下在仓库根目录执行。一次只启动一组。每次在 `probes/engine8/test.XXXXXX` 下单独输出，失败时查 `log`。

```bash
source env/base.sh
source moe/vendor.sh
(cd conf/1214 && sha256sum -c ../../env/1214.sha256)
python3 runner/reduce.py --source conf/1214 --output models/e384 --experts 384 --draft-experts 128
bash deploy/ascend/inside.sh build 1 1 1 1 1 1 1 1
ASCEND_RT_VISIBLE_DEVICES=0 python3 probes/engine8/check_paged.py
ASCEND_RT_VISIBLE_DEVICES=0 python3 probes/engine8/check_paged.py --sparse
ASCEND_RT_VISIBLE_DEVICES=0 python3 probes/engine8/check_paged.py --rotate
ASCEND_RT_VISIBLE_DEVICES=0 python3 probes/engine8/check_paged.py --rotate --sparse
ASCEND_RT_VISIBLE_DEVICES=0 python3 probes/engine8/check_share_add.py
for profile in native-ep fast-qb-ep fast-qb-wo-paged-ep fast-qb-wo-sparse-ep fast-qb-wo-inverse-ep fast-qb-wo-add-ep \
    native fast-qb fast-qb-wo-paged-dq fast-qb-wo-sparse-dq fast-qb-wo-inverse-dq fast-qb-wo-add-dq; do
  DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile "$profile" --reject || break
done
for profile in native-ep fast-qb-wo-add-ep native fast-qb-wo-add-dq; do
  DIES=0 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile "$profile" --reject || break
done
for profile in fast-qb-wo-add-ep fast-qb-wo-add-dq; do
  DIES=0,1 bash probes/engine8/replay.sh --profile "$profile" --reject || break
done
DIES=0 bash probes/engine8/replay.sh --profile native-ep
DIES=0,1 bash probes/engine8/replay.sh --profile native
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-stream-ep
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft --extras meta910,engram910,scan910
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-stream-aux-ep
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft-aux
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-stream-aux-w8-ep
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft-aux-w8
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-stream-aux-w8-wkv-ep
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft-aux-w8-wkv
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-stream-aux-w8-wkv-ep --boundary both
DIES=0,1 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-nz-draft-aux-w8-wkv --boundary both
DIES=0 bash probes/engine8/replay.sh --profile native-ep --reject
DIES=0 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-fused-wkv-ep
DIES=0 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-fused-wkv-ep --reject
DIES=0 bash probes/engine8/replay.sh --profile native --reject
DIES=0 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-fused-wkv
DIES=0 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-fused-wkv --reject
DIES=0 TRACE_RANK0=1 bash probes/engine8/replay.sh --profile fast-qb-wo-paged-ep --reject
DIES=0 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-paged-dq --reject
DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-paged-ep
DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-paged
DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-paged-dq
```

CPU 复核与导出单算子 CSV 无需 NPU。

```bash
python3 probes/engine8/verify.py
python3 probes/engine8/stages.py probes/engine8/*kernels.csv --out output/operators
```

本轮使用已展开环境及分组独立编译的库，纯 TP8 固定 `--w2-k 320`。采集标记为相对设备时间，不含主机绝对时间。只对这一版本的设备轨迹验证了阶段解析，其他内核选择可能改变边界。八路完整测试另见[八卡指南](agent-bench8.md)。
