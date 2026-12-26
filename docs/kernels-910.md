# 910B / 910C 算子清单与 SuperKernel 可行性

## 0.35 引擎中的 EP8 路径

在 `fast-qb-wo-overlap-ep` 中，主干图验证 6 个位置，草稿图生成 5 个候选。主干有 40 层，草稿有 3 层。下表按一次解码迭代列出两张图的主要设备调用。完整覆盖条件见[八卡指南](agent-bench8.md#ep8-共享专家与路由专家并行)。

| 算子 | 每轮调用 | 作用与依赖 |
|---|---:|---|
| [lx_roll_piece](../probes/w4a8/rollgen.py) | 39 | 在可相邻融合的层间执行 mHC、归一化、量化和 Q_A/KV。按 Cube 通知对应向量核反量化 |
| [lx_qb8](../qkv/qb8.asc) | 43 | Q_B 的 W8A8 投影与 RoPE。保持分页 KV 的写入顺序 |
| [分页注意力](../runner/paged910.py) | 43 | 根据可见长度选择滑窗、前缀或稀疏路径。长输入时，连续消费同一组索引的层共享选出的 KV |
| [Wo_A / Wo_B](../runner/wo910.py) | 各 43 | 先探测当前设备的 BF16 累加顺序，再选取列分块。保持两次投影与输出归约之间的依赖 |
| [lxr_ffn_gate](../probes/w4a8/gate.asc) | 43 | 交错读取门控权重与计算 mHC，输出 FP32 logits。Top-K 在下游执行 |
| [lx_ep8_dispatch、lx_ep8_gemm、lx_ep8_merge](../probes/w4a8/ep8gen.py) | 43、86、43 | 仅执行本地专家。原始 NZ 权重，两路有符号 INT4 输入，W2 保留完整 K=2304 |
| [共享专家](../runner/share8.py) | 43 组各 4 次 | 辅助流上量化、上投影、激活与下投影。跨流依赖和临时张量必须保留到汇合 |
| [lx_ep8_sum](../probes/w4a8/ep8end.asc) | 43 | 归并路由结果，保留两条分支各自的 BF16 舍入，与共享分支相加。后续归约仍由引擎提交 |

这些调用由 ACL 图重放。表中的并行和预取发生在同一层内。跨层 SuperKernel 仍需处理归约、跨流依赖、缓存读写和共享专家的生命周期。

## TP8 单分片回放实验

40 个主干层各处理 6 个 token，3 个草稿层各处理 5 个 token。下表只列出相对于早期 wr22 的变化。代码在 Ascend C 中融合局部计算，图回放仍会调度多个独立算子。当前[时间线](../probes/w4a8/winkernels831.csv)记录每次回放 693 个设备任务。真实引擎现有插件与单分片探针的覆盖范围见[八卡指南](agent-bench8.md)。

| 入口 | 运行范围 | 继续融合时需保留的条件 |
|---|---|---|
| [lxr_nz8](tp8-nz-worker.md) | TP8 主干 40 层 T6 直接读取原始 NZ | 三个引擎调用、五个设备核，保持共享专家事件和原生归约位置 |
| [lx_qb8](tp8-query.md) | 43 层，查询 W8A8 投影、缩放和部分旋转 | 投影权重布局、逐行量化尺度和 BF16 舍入。已接入可选的 fast-qb |
| [lx_wob](tp8-output.md) | 43 层的 BF16 Wo_B | 每组 256 列依照原矩阵乘的顺序累加。仍需 TP8 归约 |
| [lx_compressed](tp8-compressed.md) | 3 层 C2、1 层 C1，压缩 KV 写回 | C2 的 FP32 配对历史、分数归一化、回退写入顺序。投影是单独的核 |
| [lx_c2_fp32](tp8-rotation.md) | 3 个 C2 源层使用的 FP32 投影 | 按参考矩阵乘各列组的 K 轴顺序累加，切换设备和库需重新核对 |
| [lx_dual_gate](tp8-shared.md) | 主干门控同时输出 W8 和 W4 两种激活表示 | 独立计算尺度。主干共享专家投影仍采用原生算子 |
| [lx_share_up、lx_share_down](tp8-shared.md) | 共享专家 W8A8 对照 | 两次投影同时替换在主干整图变慢，不能用独立微测判断 |
| [lx_split_gate](tp8-gate.md) | 主干 mHC、门控和 INT4 激活拆分 | 复用归一化输出，并保留逐行尺度的标量除法 |
| [lx_resident](tp8-resident.md) | 主干 W1，以 [S4](pto-s4.md) 做点积 | 每个 token 的激活驻留 L0A，四个 Cube 分担 576 列 |
| [lx_flat_act](tp8-flat.md) | 主干 SwiGLU 和重打包 | 36 个槽位保留 Top-K 顺序，直接读取标签 |
| [lx_tokdown](tp8-down.md) | 主干 W2，640 列预排布 | 48 个向量核和 24 个 Cube 已试过局部通知，独立收尾在整轮更快 |
| [lx_window](tp8-window.md) | 两个主干滑窗和三个草稿层，可融合逆 RoPE | 分清因果掩码和非因果掩码。主干须保留六个窗口的并集 |
| [lx_short](tp8-short.md) | 38 层连续前缀注意力与逆 RoPE | 一组 Cube 与两个向量核局部同步。只支持回放用的连续布局 |
| [lx_flat_end](tp8-short.md) | 主干 W2 的反量化、加权归并和共享专家相加 | 上游须保留全部 36 个槽位及 Top-K 顺序 |

## 早期 wr22 对照

2026-12-26。以下按 [wr22 的真实调用顺序](../probes/w4a8/p0rank.py)整理。单 DIE 上的 43 层图用到了 **8 类自研算子，每层 9 次设备执行**，其中 INT4 分组矩阵乘执行两次。[设备时间线](../probes/w4a8/p1kernels.csv)的 7 次回放共 6237 条任务记录，每次 891 条，其中 387 条来自表中实现。记录数不代表耗时比例，也不能与另一引擎按不同边界统计的启动次数直接对比。

### wr22 的算子顺序

核心代码是面向 `dav-2201` 的 Ascend C，Bisheng 编译。部分文件由 Python 按尺寸生成 Ascend C。主机使用 C++ 的 PyTorch 算子注册或 Python ctypes 启动，在 torch_npu 图中回放。MIX 指一次启动内 Cube 和 Vector 核协同。下面的可行性指把设备计算代码重构进同一入口，已有的主机调用和共享库接口不能充当核内调用。

| 设备入口与源码 | 当前职责与实现 | 进入更大融合核的条件 |
|---|---|---|
| [lx_roll](../probes/w4a8/mix.asc) | MIX。复用 [mHC](../mhc/exact/fast/kernel.asc)，残差与混合、归一化、量化、W8A8 Q_A/KV 投影及反量化 | 已有预取和并行计算。当前 20 个 Cube、40 个 Vector，需与后继阶段统一分核 |
| [lxr_qkv_norm](../qkv/packed.asc) | Vector。Q 归一化及动态量化，KV 归一化、部分旋转和分页写回 | 可接到上一阶段后，保留页地址、舍入和读写依赖。Q_B 仍走外部矩阵乘 |
| [lx_wo8c](../probes/w4a8/wogen.py) | 从 [Wo_A](../attention/woa910.asc) 生成 TP8 的 BF16 Cube 特化，4096×1024 | 可复用列分块和预取。Wo_B 实验版出现 BF16 差异，当前保留原生计算 |
| [lxr_ffn_gate](../probes/w4a8/gate.asc) | MIX。FFN 前 mHC 与门控矩阵乘重叠，产出 logits | 需接收 Wo_B 归约结果。Top-K 仍在外部 |
| [lx_split_dispatch5/6](../moe/a3_kernels.asc) | Vector。路由排序、动态量化、INT8 拆成两路有符号 INT4、逆索引与专家计数 | 可复用 dispatch_impl。分块启动前要确认本组所有输入和计数已写完 |
| [lx_stream_gemm](../moe/a3_stream.asc)，上投影、下投影各一次 | Cube。NZ 权重，双缓冲，INT4×INT4，INT32 累加，输出两路 FP16。TP8 每份 288 个有效通道，物理补到 320 | 复用 Data::product 与读权重流水。重排 L1 生命周期与事件，明确何时能覆盖上一个分块 |
| [lx_v320](../probes/w4a8/p1vec.py) | 从 [A3 向量代码](../moe/a3_vector.asc) 特化。分量还原、限幅 SwiGLU、行级重量化和打包 | 与上投影尾块重叠时要等完整的 gate、up 和该行最大值就绪 |
| [lx_restore](../probes/w4a8/epilogue.asc) | Vector。下投影还原与缩放、逆路由、门控加权和共享专家相加，每 token 5 个分块 | 下投影与共享专家都需就绪。按原顺序执行两次 BF16 舍入。当前只支持全部槽位本地可见的 TP8 |

[短上下文注意力](../attention/attention910.py)中的 SMLA、Q_B、查询和输出旋转、Wo_B，门控 Top-K 以及共享专家主要使用 CANN、torch_npu 或 vLLM-Ascend 的已有算子。其他实验另有 [Triton 压缩 KV](../attention/triton910.py)、[索引处理](../attention/index_kernels910.py) 和 [HCCL 两 rank 归约](../probes/w4a8/faststack.py)。这些都不计为上表的自研 Ascend C 入口。CPU 可用 `python3 probes/w4a8/verify_p01.py` 复算记录数。

[576 列版本](tp8-projection.md)在主干的三个位置更换了设备入口。W1 使用 [lx_narrow_gemm](../probes/w4a8/narrow_build.py)，激活使用同一脚本生成的 lx_v576，W2 使用 [lx_slots_gemm](../probes/w4a8/slots.py)。草稿保持原有入口。它们仍然用 Ascend C 编写，PTODSL 只在下文的对照实验启用。

## 从局部融合到设备侧多层循环

1. **先做局部对照。** [join.py](../probes/w4a8/join.py) 已让上一层专家合并和下一层 mHC 复用 UB，但其间缺少真实归约。[EP8 原型](../probes/w4a8/inline.tail)已将打包、两次矩阵乘和两段向量处理置于同一 MIX 的一次启动中。四个全核屏障版本把[路由主干计算](ep8-screen.md)从 4.262 ms 增至 4.649 ms。这一结果来自较早的独立 EP8 算子试验。TP8 下投影与还原也已完成[同一 MIX 入口对照](tp8-projection.md)，一次全核等待并提前预取时仍多 0.186 ms。后续[分块通知](tp8-down.md)也未在整图胜出。
2. **再做跨层预取。** 在 FFN 收尾和归约期间让空闲 Cube 读取下一层 Q_A/KV 权重。现有 INT4 双缓冲按代码占 480 KiB L1，需先释放已消费的缓冲。把 20/40 和 24/48 两种网格统一到一个常驻网格，所有参与方遵守相同的屏障协议。第一版用两层地址表和双缓冲，验证后一层实际使用前一层输出和预取的权重。
3. **最后扩大覆盖。** 按每层 Wo_B 和 FFN 各一次归约验证真实八 rank 通信。外部 SMLA、Top-K 等先留在融合组之间。要实现 [Yuan Track F](yuan-superkernel-910.md) 式连续多层常驻，需要将组内剩余算子和通信改成可在设备端调用的实现。现有 ACL 图回放仍有上述独立启动。

## PTODSL 适合做什么

已在 A3 上用 PTODSL 实现 **W8A8 Q_A/KV 的分段乘加和 W2 的向量还原片段**，保留原生 INT4 路径。[双轮探针](../probes/pypto910/rolling.py)也已通过真机数值检查，尚需用后一层实际消费前一层输出的负载验证跨层流水。

- [PTOAS v0.86](https://github.com/hw-native-sys/PTOAS/releases/tag/v0.86) 与 0.79 对同一组显式调度的 A2/A3 探针生成了[相同的设备反汇编](../probes/pypto910/evidence.txt)。后续已在 A3 真机运行 0.86 版本，并完成[混合 QKV 对照](pto-mix.md)。现有数据不足以证明同调度下混合实现更快。
- [A2/A3 TMatmul 类型检查](https://github.com/hw-native-sys/pto-isa/blob/bf766f127740d39efc25588083623cd389013542/include/pto/npu/a2a3/TMatmul.hpp#L97-L106)中的整数输入组合是 INT8×INT8 累加到 INT32。直接重写现有双路有符号 INT4 路径需要新增支持或自行提供设备实现。这个约束适用于该 PTO 模板，A3 的 Ascend C 代码已经在用 INT4。
- [PTODSL 的混合后端示例](https://github.com/hw-native-sys/PTOAS/blob/v0.86/ptodsl/examples/mixed_backend_kernel_module.py#L11-L46)以 A5 为目标，模块边界传 GM 指针和标量。本项目在 A3 上通过构建期提取设备函数，把 INT4 与 PTODSL 向量片段放进了同一个 MIX 入口。具体实现见[下投影试验](tp8-projection.md)。
