# PyPTO 能替代 Yuan 的哪些 CANNBot-DSL 功能

后续已在 A3 验证 [PTO 有符号 INT4 扩展和 144 列预排布](pto-s4.md)。该组合在 TP8 单分片回放中为 11.195 ms。

2026-12-25 核查。**可以先用 Python 验证跨轮预取和 Cube/Vector 协作。** 当前最直接的入口是 PTOAS 自带的 `ptodsl`。CANN PyPTO Tensor 可用于投影、归一化等算子的功能原型。W4A8 路由专家先沿用本项目的 Ascend C。下文只有 CPU 仿真、离线编译与源码核查，没有新的 NPU 时延数据。

2026-12-26 补充。后续已完成 [PTOAS 0.86 在 A3 上的设备验证、混合编译和整图测试](pto-mix.md)。下文保留最初的离线验证过程。

## 同名框架与版本

| 路线 | 本次核查的版本 | 910 A2/A3 的边界 |
|---|---|---|
| CANN PyPTO Tensor，`pypto.frontend.jit` | 借卡机 CANN 9.3.0.P253 随附 PyPTO 0.3.0，包元数据构建于 12 月 3 日。[上游 9.3.0 分支][ver]和 [master][pkg] 标为 1.0.0 | [Tensor 支持 A2/A3][tensor]。编译器负责切分和调度，需检查生成代码中的 GM 读写 |
| CANN PyPTO Pro，`pypto_pro.language` | 本机配置、9.3.0 分支与 [master 的目标表][pro] 均无 DAV_2201 | [官方支持表][matrix]列明 Pro 不支持 A2/A3。[SuperKernel 示例][sk]也限定 Ascend950。目标枚举能解析 2201 不代表有编译后端 |
| hw-native-sys PyPTO，`pypto.language` | [主分支 d55df50][req]要求 PTOAS ≥ 0.85。机上 CANN 包没有 `pypto.language` | [Ascend910 后端][features]支持混合 Cube/Vector、跨核环形缓冲和软件流水。自动生成的部分[跨核传输经 GM][gm]，不支持 MX matmul。可独立评估，建议隔离环境以免同名包冲突 |
| PTODSL，`from ptodsl import pto` | 机上 PTOAS 0.79，对照 [上游 v0.86][release]，分别加载各自配套的 PTODSL | 两版都能生成 A2/A3 MIX 对象。0.86 改进了片上内存规划和同步处理。本探针显式指定缓冲区和同步，不能用它判断自动优化的收益 |

已将 0.86 wheel 校验后装入远端实验目录的 `v086/`，没有替换系统 CANN、PyPTO 或 PTOAS。仅核查了 CANN PyPTO 1.0.0 和 hw-native-sys PyPTO 的源码，未安装这两个版本。0.86 是 PTOAS 的版本号。

## 本次验证

### CANN PyPTO Tensor 在 A3 模拟目标上的数值

[tensor.py](../probes/pypto910/tensor.py) 以 CPU 张量和 `RunMode.SIM` 指定 `Ascend910_9363`。实际借卡型号为 `Ascend910_9382`。用 6 × 128 的 INT8 激活和 128 × 5120 的 INT8 权重，做 INT32 累加、固定缩放、FP32 残差相加及无 gamma 的 RMS 归一化。K 已裁剪。30,720 个输出均有限，相对 PyTorch 参考的最大绝对误差为 4.77 × 10⁻⁷，断言通过。缺少可选依赖 Plotly，绘制流水图的脚本报错，数值检查已正常结束。

这组切分生成了 1 个 AIC、4 个 AIV 计算函数，仿真任务表有 40 个 AIC 和 23 个 AIV 任务。AIC 源文件把 INT32 中间结果从 L0C 写到 GM，第一个 AIV 函数又从 GM 读入 UB。一次 Python 调用仍可能产生多次数据搬运。这里的任务数不能当作硬件启动次数。

### PTODSL 编译跨轮预取

[rolling.py](../probes/pypto910/rolling.py) 使用一个 MIX block 的布局，轮数由运行时标量指定，输入缓冲区只容纳 1 或 2 轮。Cube 将第一个权重块读入固定 L1 地址，计算 INT8 矩阵乘并将 INT32 结果写到 GM。两侧同步后，Vector 两个子核分行做加法，Cube 在同一区间内预取下一块权重。下一次同步后进入下一轮。探针通过 PTOAS 的底层 MLIR 接口设置 FFTS，依赖 PTODSL 的内部解包函数。

| PTOAS / PTODSL | A2 目标 | A3 目标 |
|---|---|---|
| 0.79 CANN 随附版 | 离线编译通过 | 离线编译通过 |
| 0.86 隔离版 | 离线编译通过 | 离线编译通过 |

[四组编译摘要](../probes/pypto910/evidence.txt)中的设备代码段反汇编文本 SHA-256 相同。本地生成的反汇编可见 AIC 与 AIV 两个入口、循环回跳、`MOV_OUT_TO_L1`、`MMAD.s8`、`VADD.s32`、`SET_CROSS_CORE` 和 `WAIT_FLAG_DEV`。同一套 CANN 头文件和 Bisheng 下，这个显式调度探针的指令序列未因升级而改变。

各轮激活独立，只有权重预取跨轮。原离线探针不包含真实 mHC、跨层残差传递和 EP8。[新增的启动脚本](../probes/pypto910/run_rolling.py)从运行时取得 FFTS 地址，在 A3 用一个常驻 MIX block 通过单轮和双轮数值检查。尚未测量跨轮预取实际隐藏的时间。

## 应用到 910 W4A8 的取舍

1. **优先验证层尾与下一层 QKV_A。** 从[原计划 P0/P1](yuan-superkernel-910.md)缩到一个连续边界，使用相同权重和输入对比独立内核、单内核串行、单内核重叠三种路径。检查第二轮读的确实是第一轮生成的激活，再比较每层净节省的微秒数。
2. **保留 INT4 专家计算。** [上游 PyPTO Tensor matmul 类型表][op]未列 INT4。[A2/A3 PTO-ISA 的 TMatmul 类型约束][isa]仅列 INT8 × INT8 累加到 INT32，以及三类浮点输入。即使框架能表示 INT4，当前也无法靠该模板直接替换 [a3_stream.asc](../moe/a3_stream.asc) 的 INT4 拆分路径。保留原生实现或封装整个混合内核，单独调用外部算子会引入新的边界。
3. **参考已有 V4.1 实现时分清并行方式。** [pypto-lib 的 A3 实现][a3ref]为 W8A8、EP16、TP1/2/4，融合 MoE 通过 [C++ 外部 1C2V 内核][extern]实现。[V4.1 TP8 低时延路径][lowlat]面向 A5，关键注意力和 MoE 同样使用手写 C++。这两条路径都不能直接作为本项目 EP8 W4A8 的性能基线。

## 复核

在配有对应依赖的容器内执行以下命令可重跑仿真和编译。仿真首次运行会生成 `output/`，版本对照脚本每次新建输出目录。复跑只需要 CPU 和 CANN 编译工具链。

```bash
# 从仓库根目录执行
source env/base.sh
cd probes/pypto910
(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tensor.py)
bash compare.sh v086
```

仓库保存了 [对照脚本](../probes/pypto910/compare.sh)、两个 Python 源文件和摘要。换环境复跑时，脚本与 `rolling.py` 放在同一目录。上述 0.86 使用 CPython 3.12、Linux aarch64 [官方 wheel][wheel]，SHA-256 为 `9f0d6b7342ca0b99ea410279424522ccff876bc71dc634906cff675dc3578c01`。

[ver]: https://gitcode.com/cann/pypto/blob/d31a2c9875b0566a245422d0511e41e1859576e4/docs/zh/install/build_and_install.md#L5-L15
[pkg]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/pyproject.toml#L18-L22
[tensor]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/docs/zh/guide/introduction.md#L71-L82
[pro]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/python/pypto_pro/runtime/compile_config.py#L239-L262
[matrix]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/docs/zh/guide/introduction.md#L133-L143
[sk]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/examples/03_advanced/superkernel/superkernel.py#L79-L89
[op]: https://gitcode.com/cann/pypto/blob/e430b49d52743a9bf2a555bbf358763015ad2fde/docs/zh/api/tensor_api/operation/pypto-matmul.md#L68-L97
[req]: https://github.com/hw-native-sys/pypto/blob/d55df507009337eda6e8c954982e26cdf2e8e25d/python/pypto/backend/_ptoas_locate.py#L21-L26
[features]: https://github.com/hw-native-sys/pypto/blob/d55df507009337eda6e8c954982e26cdf2e8e25d/docs/en/user/appendix/00-feature-matrix.md#L7-L23
[gm]: https://github.com/hw-native-sys/pypto/blob/d55df507009337eda6e8c954982e26cdf2e8e25d/docs/en/dev/passes/31-skew_cross_core_pipeline.md#L1-L12
[release]: https://github.com/hw-native-sys/PTOAS/releases/tag/v0.86
[isa]: https://github.com/hw-native-sys/pto-isa/blob/fceaa174749e7fed5eecffea94f2daaebdb1ed18/include/pto/npu/a2a3/TMatmul.hpp#L101-L113
[a3ref]: https://github.com/hw-native-sys/pypto-lib/blob/c987af5c9397e3c173633a580e0f0c2ee528999e/docs/models/deepseek_v4_1_flash_w8a8/index.md#L1-L17
[extern]: https://github.com/hw-native-sys/pypto-lib/blob/c987af5c9397e3c173633a580e0f0c2ee528999e/models/deepseek_v4_1_flash_w8a8/decode_moe.py#L210-L226
[lowlat]: https://github.com/hw-native-sys/pypto-lib/blob/c987af5c9397e3c173633a580e0f0c2ee528999e/docs/models/deepseek_v4_1_flash_lowlat/kernel_support.md#L1-L17
[wheel]: https://github.com/hw-native-sys/PTOAS/releases/download/v0.86/ptoas-0.86-cp312-cp312-manylinux_2_34_aarch64.whl
