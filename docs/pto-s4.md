# PTO 的双 INT4 字节与 TP8 上投影

2026-12-26。实现在仓库内增加 [TMATMUL_S4、TMATMUL_ACC_S4](../probes/pypto910/s4.hpp)。保留现有 CANN 和 PTOAS 安装。核查的 [A2/A3 TMatmul](https://github.com/hw-native-sys/pto-isa/blob/bf766f127740d39efc25588083623cd389013542/include/pto/npu/a2a3/TMatmul.hpp#L97-L106) 没有 S4 输入组合，单纯允许某个新类型不能自动选中所需的乘加指令。

## 两个半字节的含义

每个字节按低、高四位依次存储 K 轴相邻的两个有符号值，各自范围为 −8 至 7。用 INT8 tile 进行搬运，乘加传给底层 mad_s4 的 K 等于字节宽度的两倍，累加为 INT32。普通 INT8 点积会把每个字节作为一个数。W4A8 还要把每个激活拆成两行，满足 `q = 16 × hi + lo + 8`，还原时要加上 8 倍权重通道和。该拆分与 K 轴的打包是两件事。

[PTODSL 探针](../probes/pypto910/s4_probe.py)只对专用函数的两处 EmitC 调用替换指令名，保留标准 INT8 内核作为反例。依赖 PTOAS 0.86 私有构建接口，未增加通用 MLIR i4 类型。两个目标的[反汇编检查](../probes/w4a8/s4asm.jsonl)显示 MMAD.s8 变为 MMAD.s4。A3 使用 20 组相同的输入字节检查 16×512 与 512×192 点积，覆盖单侧半字节为零、极值及随机值。两种解释各自与 CPU 一致，61,440 个结果中 61,437 个互不相等。另有 30,720 个 W4A8 还原值正确。[真机脚本](../probes/pypto910/run_s4.py)和[真机记录](../probes/w4a8/s4hw.jsonl)。A2 仅做了离线编译。

## 43 层对照

沿用[上一轮](tp8-projection.md)的 40+3 层独立权重和前 96 组引擎路由。仅改主干 W1。先用三组轮换权重筛选 88 个变体，再对完整权重做以下比较。新布局把 576 个有效输出按 4 组 144 列转置成连续的 `[384,4,80,144,32 bytes]`，按 K=1280 读入 L1、K=320 从 L0 乘加。这样 36 个路由槽拆成 144 个任务，24 核各 6 个，避免 192 列版的 108 个任务产生长短不一的尾轮。保留双缓冲。首次试验遇到 L0A 冲突，最终版从运行时读取片上地址并对打包版的 MTE1 加屏障。

[构建器](../probes/w4a8/s4gen.py)沿用原生搬运和 Fixpipe。PTO 版本通过[片上 tile 封装](../probes/w4a8/s4tiles.hpp)调用同一个 S4 扩展。整图没有调用上述独立的 PTODSL 探针。以同一批设备指针轮流承载两份 W1，每 16 个输入交替两种布局顺序。转换、主机复制和预热不计时，每种布局内随机交错回放。主机另外使用 47,815,065,600 字节。第二轮反转各布局内部的候选捕获顺序。每候选每轮两份图，direct 单份。下表单位 ms。

| 路径 | 831 | 2479 | 均值 | 原始回放 P95 |
|---|---:|---:|---:|---:|
| direct | 12.852 | 12.844 | 12.848 | 12.949 |
| 原 narrow192x2 | 11.620 | 11.645 | 11.632 | 11.705 |
| NZ 192，原生特化 | 11.533 | 11.544 | 11.539 | 11.573 |
| NZ 192，PTO | 11.669 | 11.675 | 11.672 | 11.733 |
| 144 预排布，原生，调度 2 | 11.214 | 11.224 | 11.219 | 11.339 |
| 144 预排布，PTO，调度 2 | 11.183 | 11.208 | **11.195** | **11.273** |
| 144 预排布，原生，调度 0 | 11.229 | 11.214 | 11.221 | 11.317 |
| 144 预排布，PTO，调度 0 | 11.268 | 11.271 | 11.269 | 11.344 |

最快组合比同轮 narrow192x2 节约 0.437 ms，192 组配对均胜出。PTO 与同排布同调度的原生版仅差 0.024 ms，小于重复捕图差距。不能归功于语言。独立[时间线](../probes/w4a8/s4kernels.csv)对应 2479 的原生 144 列调度 2，上投影阶段合计 2.039 ms。两轮各对 7 个候选的 125,337,600 个输出值逐值比对。每个重复图还抽查了 3 组中间量。单 DIE 没有通信、真实权重或引擎采样，不能换算八卡 TPS。

[独立筛选](../probes/w4a8/s4screen.jsonl) · [831](../probes/w4a8/s4rank831.jsonl) · [2479](../probes/w4a8/s4rank2479.jsonl) · [检查记录](../probes/w4a8/s4checks.txt) · [复核](../probes/w4a8/verify_s4.py)。按[复跑说明](reproduce.md)准备公共内核与 PTO_OVERLAY，再执行 `bash probes/w4a8/p01_repro.sh s4 "$PTO_OVERLAY"`，需要 A3 和充足主机内存。

## huawei-csl/pto-kernels 能借用什么

核查 [c5bddbd](https://github.com/huawei-csl/pto-kernels/tree/c5bddbd85a0a667133d8a8ecb47851e0607ea3ab)。构建 A2/A3 需显式选 dav-2201 对应的 SOC_VERSION。优先看 [Flash Attention 分块同步](https://github.com/huawei-csl/pto-kernels/blob/c5bddbd85a0a667133d8a8ecb47851e0607ea3ab/csrc/kernel/kernel_flash_attention.cpp)和 [GDN 常驻流水](https://github.com/huawei-csl/pto-kernels/blob/c5bddbd85a0a667133d8a8ecb47851e0607ea3ab/csrc/kernel/gdn_mega/fused_pipeline.h)，用于下一轮 W2 到向量还原的就绪通知。它们的算法与 V4.1 MoE 不同。[INT4 Hadamard 示例](https://github.com/huawei-csl/pto-kernels/tree/c5bddbd85a0a667133d8a8ecb47851e0607ea3ab/examples/jit_cpp/fast_hadamard/fuse_int4_dynamic_quant)演示动态量化和双值打包，[swizzle 示例](https://github.com/huawei-csl/pto-kernels/tree/c5bddbd85a0a667133d8a8ecb47851e0607ea3ab/examples/jit_cpp/matmul_swizzle)针对 FP16。未找到可直接替换本实验的 TP8 W4A8 路由专家实现。没有引入该仓库作为运行时依赖。
