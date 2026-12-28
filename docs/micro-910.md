# 一个逻辑设备上的无权重筛选

适用于 A2 和 A3。需要已分配的空闲设备、本地 vLLM-Ascend 0.35 openEuler 基础镜像和仓库源码。无需模型目录、分词器、模型服务或八路 HCCL。命令不挂载权重，不构建完整的模型镜像。只把该项需要的源码复制到临时目录，在禁网容器里运行。设备和镜像选择沿用 [Agent 指南](agent-bench8.md)。

## 怎么跑

按[本轮任务](agent-next.md)选择一项。假设已用 `DEVICE` 指定一个空闲的逻辑设备编号，`ROUND` 为执行方使用的轮号。

```bash
OUT="runs/micro-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
./bench8.sh micro --offline --version 0.35 --devices "$DEVICE" \
  --micro-suite tp --micro-layers 4 --micro-samples 32 --output "$OUT"
python3 deploy/ascend/feedback.py --micro "$OUT/micro.json" --round "$ROUND"
```

只给设备列表时选第一张。日志出现 `Verified` 后，可直接对已有的 `micro.json` 重复运行导出命令，无需重复占卡。每次设备测试使用新目录。若出现逐值错误或缺少层，测试中止，保留本地日志并反馈脱敏错误类型。不能通过修改容差或跳过验证让它通过。

| 改动 | 选择 | 检查范围 |
|---|---|---|
| 位置查表或 mHC 末端 | `--micro-suite tail` | T5、T6，int32 和 int64 位置，原生对照，64 次图回放，每个样本 32 次调用 |
| W8A8 共享专家 | `--micro-suite shared` | 40 层独立投影，原生、整网格和两种限制块数的实现，32 个样本 |
| T6 共享专家上下投影 | `--micro-suite sharepair` | 40 层、5 条路径、32 组相同输入，无路由与通信 |
| EP8 路由专家和共享分支 | `--micro-suite ep` | 每层本地 48 个主干专家，草稿 16 个，W2 K=2304 |
| TP8 路由专家和共享分支 | `--micro-suite tp` | 每层 384 个主干专家切片，草稿 128 个，W2 物理 K=320 |
| Wo 或分页注意力 | `wo-check` 或 `paged-check` 独立动作 | 见 Agent 指南。完全合成的分页检查先取消 `MODEL_DIR` |
| 跨卡归约 | `comm-check` 独立动作 | 需要八个空闲逻辑设备，无需权重 |

## 一次编译完成初筛和复测

使用 `--micro-suite tp --micro-promote overlap` 或 `--micro-suite ep --micro-promote serial`。默认用 64 个样本。四份独立 W4 专家权重轮换服务全部 40 层的路由，40 个 W8 分支仍各持有独立权重。只对选定的 T6 比较作升级决策。可选 `routed`（自研 W4 对 CANN）、`serial`（两支串行对原生两支）、`overlap`（两支并行对自研串行）。满足下文的配对筛选标准，才再生成 40 份独立 W4 权重。两阶段使用同一套已编译的二进制。草稿采样数相同时复用 T5 结果，第二份文件明确记录 `reused_draft`，统计时不要算作额外观测。输出文件为 `micro.json` 和通过后产生的 `micro40.json`，分别导出。

也可以只用 `--micro-layers 4` 初筛或 `--micro-layers 40` 复测。两者都包含三层草稿图。前者在 `config.all_layers=true` 的版本下也回放 40 个不同位置，老版本只测头四层。保留较小的权重集会提高缓存命中率，禁止直接把初筛绝对值当成 40 层结果。测试先按 ModelSlim 装载路径处理，再由 0.35 的 AllGather 本地专家接口调用。选 `--micro-samples 16|32|64|96` 调整采样数。先预热四次，使用同一组激活、概率和路由，逐次随机打乱各路径的图回放顺序。计时用 NPU 事件，排除输入准备和回读比对。主干、草稿在独立进程依次运行。

- 默认允许 6 个并行 CPU 构建任务。用 `--build-jobs 1` 串行执行，或设为 1–16 之间的值。原 `--micro-jobs` 选项也可用。T6 和 T5 先共用一次源文件生成，再并行编译。host 绑定先生成对象，等待对应设备库全部成功后才链接。任一子任务失败都阻止设备测量。
- 测试用 INT4 张量保持相同随机数、校正偏置与缩放，在打包前先覆盖 256 种有符号半字节对，再逐字节核对首层 W1、W2 和 CANN 的结果。主干共核对 849,346,560 字节，草稿 283,115,520 字节。只改变数据准备。
- 若已有获准的真实八路固定公开提示词回放包，可加 `--micro-routes "$PACKET"`。只接受 `feedback.py --route-profile` 导出的八路重编号 JSON。选定长度的配对步数须覆盖计划的全部样本。容器只得到所选步数的整数表，反馈摘要中的 `route_source` 区分 `bench8` 和 `builtin`。不得使用业务请求。
- `--kernel-cores auto` 读取实际核数和设备限制。可传 20 或 24 对比选定内核的分块。改变网格不会把 A3 变成 A2。
- `--micro-length 128` 或 `2048` 选择[仓库已有路由](../probes/w4a8/routes.npz)。只改变专家负载，未运行长上下文 attention。
- EP8 默认 `--micro-owner busy`。每层每步按不同专家数最多、命中槽位数最多、编号最小的顺序选择一个归属区间，旋转到本地。可改为 0 到 7 之间的数字测固定分片。最忙分片用于压力测试，各层实际耗时最大的 rank 仍需八卡采集。
- 40 层 W4 测试需预留一张显存充足的设备。在 A3 上，主干分配峰值约 33.5 GiB（EP）或 35.5 GiB（TP），还要为运行时、编译和缓存预留空间。四层初筛的对应峰值约 4.5、4.8 GiB。

## 看哪个指标

`micro.json` 保留每个样本和摘要。反馈程序重算统计，只导出配置、汇总数值和判断。时间是每层或每次调用的微秒。每个 T6、T5 样本逐值比较整组 BF16 输出。检查本地专家层数、实测覆盖、图捕获和 W2 布局。

| 指标 | 范围 |
|---|---|
| `routed_vs_cann` | 自研路由专家相对 vLLM-Ascend 原生 W4A8 |
| `serial_vs_cann_shared` | 自研 W4A8 和 W8A8 串行，含融合加法，相对原生两支及加法 |
| `overlap_vs_serial` | 两支并行相对串行。TP8 并行组还限制共享分支的核数 |
| `overlap_vs_cann_shared` | 双流组合相对原生两支及加法 |

`delta_us` 为基线减候选，正值代表节省。每组都有均值、中位数、P95 和配对胜场。用固定种子对配对差值重采样 500 次，报告均值的约 95% 区间。初筛建议 `promising` 同时要求区间下界为正、至少四分之三配对胜出、P95 退化不超过 2%。这是实验选取标准。短时连续样本会相关，需要跨运行确认。

专家测试从 Top-K 后开始，各分支包含各自的量化，使用一致的路由投影网格比较两种调度。完整引擎中共享分支可以在 Top-K 结束前启动，TP8 门控还可提前生产量化结果。这里没有那段提前量，也没有 attention、HCCL、Engram、拒绝采样或服务调度。分支结果用来筛选和定位争用，不直接换算成完整模型步时或 TPS。

## A3 实测例子

A3 的 24 个 Cube、48 个 Vector，自动网格，L128 的路由，40 层 T6 和 3 层 T5 各 64 个样本。EP8 采用逐层最忙负载。下表为单层均值，单位为微秒。

| 组别 | 原生 W4 | 自研 W4 | 原生两支 | 自研串行 | 自研双流 | 双流胜串行 |
|---|---:|---:|---:|---:|---:|---:|
| TP8 T6 | 286.25 | 79.85 | 340.27 | 100.21 | 84.77 | 64/64 |
| EP8 T6 | 231.78 | 115.46 | 273.48 | 135.94 | 155.47 | 0/64 |
| TP8 T5 | 188.38 | 107.02 | 225.47 | 109.17 | 109.24 | 41/64 |
| EP8 T5 | 162.26 | 112.61 | 202.00 | 112.88 | 112.52 | 40/64 |

用解压的 0.35 环境运行容器内入口，两个 DIE 各测一组。从无编译产物开始，含启动、编译、数据准备及验证，EP8 约 147 秒，TP8 约 196 秒。单独的 tail 与 shared 探针各约 32 秒。

复测改为双任务编译、逐字节验证的快速打包和条件升级，EP8 从冷启动到完成初筛与 40 份权重复测共约 113 秒，TP8 约 145 秒。EP8 的初筛与复测中，双流相对串行分别慢 15.7% 和 15.3%。TP8 则分别快 17.2% 和 15.0%。两种模式的排序一致。完整模型的共享分支可能在路由前启动，不能据此直接淘汰真实引擎组合。不同驱动、芯片、编译器与负载下会变化。这里只记录 A3 的运行结果，A2 应独立测量。

[合成实验的原始样本](../probes/engine8/micro)可在 CPU 侧复核。记录的 revision 带 `-dirty`，代表本次代码提交前的测试构建。执行 `python3 -m unittest discover -s deploy/ascend -p test_micro910.py` 即可检查。完整引擎裁剪实验见[位置查表和逐层负载](tail-910.md)。

## 共享专家上下投影

指定 `SOC=a2` 或 `SOC=a3`、已确认空闲的单个逻辑设备号 `DEVICE` 和本轮整数 `ROUND`。用已经核实过的对应机型 0.35 openEuler 镜像。镜像由标签覆盖时，沿用该机的 `BASE_IMAGE`。本测试无需模型文件，四个 CPU 编译任务可并行。仅在其他测量结束且该设备仍获准独占时执行。

```bash
set -euo pipefail
: "${SOC:?a2 or a3}" "${DEVICE:?one device}" "${ROUND:?integer}"
[[ "$SOC" =~ ^a[23]$ && "$DEVICE" =~ ^[0-9]+$ && "$ROUND" =~ ^[0-9]+$ ]]
OUT="runs/sharepair-$SOC-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
env -u MODEL_DIR ./bench8.sh micro --soc "$SOC" --version 0.35 --offline \
  --devices "$DEVICE" --micro-suite sharepair --build-jobs 4 --output "$OUT"
python3 -B deploy/ascend/feedback.py --micro "$OUT/micro.json" --round "$ROUND"
```

查看 `t6_shared_pair`，每条路径的 `checked_per_path` 应为 45,964,800。记录实际核数、可用核数、网格、五组的每层均值和 P95、`both_vs_current` 和相对 CANN 的绝对耗时。只有逐位核对通过、配对区间下界大于零、至少 24/32 对更快且 P95 增幅不超过 2% 的路径才进入双流测试。若同时改两处仍慢于只改一处，保留更快的组合。该测试没有路由专家、跨卡通信或解码循环。下一步先验证双流重叠，再测整步。参考[实现与单设备记录](../probes/engine8/shared_down/README.md#共享专家整条分支)。
