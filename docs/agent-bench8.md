# 在 A2 / A3 上验证真实 W4A8 的单请求解码

A2 当前先做[任务 06 单卡 Host 优化](b3-compare.md)。通过后依次测 2、4、8 张卡。A3 的[双组八设备任务 05](paired-a3.md)暂停。本文的八卡命令仅供对应档位参考。

**当前入口**　请先读[分平台任务队列](agent-next.md)。`quick-check` 与 `micro` 不加载模型。八卡性能筛选显式使用 `--weights dummy`。本文其余命令默认使用真实权重，按任务选择组别。

本指南给持有模型和设备权限的内网 Agent。目标是在**单机八个逻辑设备**上测 DeepSeek V4.1 Flash 的真实解码速度，分别报告平均 step、P95、实际输出 TPS、接受长度和固定 4.661 的折算 TPS。入口为仓库根目录下的 [bench8.sh](../bench8.sh)。

**优先看 EP8 候选时使用 `--suite first-ep`。** 依次启动 `fast-qb-wo-overlap-ep` 和 `native-ep`。未启用 `--diagnose` 时，候选结束即生成 `summary-fast-qb-wo-overlap-ep.json`，打印 `FIRST_EP` 后才加载原生组。两组均完成后，`summary.json` 保留 canary 配对状态。未测重放时只报告观测值。后续采用 `--diagnose --rank-trace` 时两组都完成再判断重放，避免单组重放波动阻止原生对照。

需拆分收益时可参考[纯 TP8 分核对照](#纯-tp8-分核对照)、[增量验证](#增量验证)、[EP8 按核数选专家排布](#ep8-按核数选专家排布)和[共享专家并行](#ep8-共享专家与路由专家并行)。对比两次启动的贪心输出可用[跨轮检查](#跨轮排查贪心漂移)，无需重跑旧镜像。

文中 L128 和 L2048 分别指 128 和 2048 个输入 token。两组默认各生成 512 个 token。每次 DSpark 给出 5 个草稿，主干一次验证 6 个位置，step 为稳定期相邻两轮的入口间隔。归一化吞吐为 `4661 / step_ms`，实际吞吐另按首尾输出时间和实际 token 数计算。

## 无权重快速筛选

仅在[当前任务](agent-next.md)安排微测时运行[单卡微基准](micro-910.md)。只启动基础镜像和选定脚本，使用独立的 dummy 权重，不需要配置 `MODEL_DIR`。运行 `./bench8.sh micro --offline --version 0.35 --devices 0 --micro-suite tail` 可单独检查 T5/T6 位置查表和 mHC 末端。把 0 替换为已分配的设备号。

## 并行编译

首次构建会准备编译层。保留本地 Docker 缓存，沿用同一基础镜像、组件组合和 `--build-jobs`，只改 Git 版本号、`runner/` 或评测脚本时可以复用该层。编译入口 `inside.sh`、`build910.py`、算子源码或编译参数更改时仍需重编。用构建日志中编译步骤的 `CACHED` 或 `Using cache` 确认命中。单独运行的 `micro` 不使用这个编译层。

`./bench8.sh micro`、`build` 与 `all` 支持 `--build-jobs 1` 到 `--build-jobs 16`，默认上限为 6。CPU、内存充足时，完整构建可用 `--build-jobs 8`。微基准编译 TP8 时最多可同时跑六项，EP8 最多三项。此参数限制同时执行的构建任务，编译器内部可能使用多个线程。NPU 测量按原顺序进行。

`BUILD_SUMMARY` 中 `elapsed_s` 是编译墙钟时间，各项 `task_s` 包含重叠，不要相加当作总耗时。若失败，查第一条 `BUILD_FAILED` 的任务名和原编译错误。资源受限时可设为 1 或 2。构建过程保留 bisheng 整库设备链接，不需要手动给 bisheng 传 `-j`。

## 单设备快速排查 Wo 投影

若曾出现 `LX_WO8 Wo_A preflight mismatch`，先在一张空闲设备上运行。以下命令直接使用本地 0.35 openEuler 基础镜像，只编译两个输出投影。容器不挂载模型，不启动 HCCL。A3 可改用 `--soc a3`，也可省略 `--soc` 自动识别。指定单个设备编号，或从已有八设备列表取第一个。

```bash
./bench8.sh wo-check --soc a2 --version 0.35 --offline --devices "${DEVICES%%,*}"
```

若没有设置 `DEVICES`，请将最后一个参数换成已分配的空闲设备号。回传 6 行 JSON 中的 `cores`、`coverage` 和 `median_us`，覆盖 ND/ND、NZ/NZ、ND/NZ 的 T6 和 T5。计时按原生、仅 Wo_A、仅 Wo_B、同时替换排列，单位为每层微秒。单设备测试使用合成权重。真实引擎仍需重新组装镜像并核对 8 个 rank。

## 引擎内归约选项

只在[本轮任务](agent-next.md)明确安排替换归约时，先做 `comm-check --comm-precision`。八个 rank、两种图和两次独立启动均稳定才考虑相应候选。沿用默认原生归约的整模组无需先做替换实验。

| 参数 | T6 与 T5 的隐藏状态 SUM |
|---|---|
| `--sum-method native`（默认） | 保留 vLLM / HCCL 原有实现 |
| `--sum-method gather` | BF16 AllGather 后按 rank 顺序累加 FP32，最后一次舍入为 BF16 |
| `--sum-method fp32` | 把本地输入转为 FP32，做 FP32 AllReduce，再转回 BF16。归约顺序仍可能影响结果 |

这两个试验方法需用当前版本组装镜像和图模式草稿。使用 `--hccl-mode aiv` 可请求与精度探针相同的展开设置，前提是已核对适用条件。每次运行的所有组使用相同方法，包含原生对照。指定非默认值时，`native-ep` 表示保留原生模型算子并替换相同归约，不能当作官方默认速度。对外比较官方性能需保留独立的默认对照。报告、审计及回传均保留 `sum_method`。

- 在读取完整模型之前，HCCL 预检另外对两种形状做图捕获和交错输入逐值检查。FP32 SUM 预检只用可精确求和的整数。浮点重放仍需看独立通信探针。
- 仅替换 TP 组捕获中的连续 BF16 同步 SUM，形状为 6×5120 或 5×5120。保留预填充、普通词表 AllGather 和其他形状。`inspection.json` 要求各 rank 捕获 81 次主干与 7 次草稿。动态长度有三个主干图，每个图 81 次，共 243 次。每个实际步骤只回放其中一个主干图。
- `--rank-trace` 根据紧邻的 AllGather 和 `lx_rank_order_sum` 确认 88 个边界。区间从收集开始计到本地求和结束。`gather_kernel_ms` 包含词表等其他 AllGather，不能与这些边界重复相加。FP32 模式仍按 AllReduce 本身划界，前后类型转换留在相邻间隔。参考[分片结果](comm-graph.md#双路裁剪引擎内的归约替换)。

## 无权重八路通信对照

有 8 个空闲且已分配的逻辑设备时，先核对单机对称组网。参见 [CANN 的 HCCL_OP_EXPANSION_MODE 说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/hcclug/hcclenvref_07_0009.html)。AIV 对适用拓扑、数据类型和并行通信域有条件限制。不要在多个通信域并行的配置上强开。以下测试只用一个本地通信组，使用同一台机器已经预载的 0.35 openEuler 基础镜像。A3 将 `--soc a2` 改成 `--soc a3`，也可自动识别。无需加载检查点、组装镜像或设置 `MODEL_DIR`。

```bash
OUT="runs/comm-$(date +%Y%m%d-%H%M%S)"
./bench8.sh comm-check --soc a2 --version 0.35 --offline --output "$OUT"
```

需要隔离求和顺序时，用独立输出目录为 `comm-check` 加 `--comm-precision`。前提与上述 AIV 诊断相同。它会为两次方向相反的测试分别启动新进程组，三种方法共享一次进程初始化。给定相同 BF16 输入，第二种方法转换成 FP32 再归约，第三种使用 BF16 AllGather 和一个固定顺序的 Triton 求和内核，两者最后均转回 BF16。计时包含所有转换。不能与 `--hccl-mode deterministic` 组合。输出说明见[归约精度对照](comm-graph.md#归约精度对照)。此选项不改变模型的归约方法。

可另传 `--hccl-mode deterministic`，比较继承配置与 `HCCL_DETERMINISTIC=true`，保留其余环境变量。参考 [CANN 确定性配置](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/hcclug/hcclenvref_07_0010.html)。已经打开该设置的镜像没有可比较的变化。此选项仅用于定位数值不稳，不能保证模型输出一致。下列 ABBA 说明适用于默认展开模式对照。

1. 保留输出的四行 `HCCL_GRAPH` 和本地 `$OUT/comm.json`。采用 ABBA 顺序，每次用独立的 torchrun 启动。A 保留镜像环境，B 显式请求 AIV。如果镜像本身设置了 AIV，B 会清除展开模式以测默认行为。不会清除确定性设置。检查每个结果中的 `env`。
2. 每次图回放连续执行 81 次 6×5120 和 7 次 5×5120 的 BF16 SUM，对应单步的两种主要消息尺寸。64 个计时样本分别取 8 个 rank 的最大时长，汇报均值、中位数、P95 和单次均值。验证精确整数输入，再用同一组随机 BF16 图回放 6 次，报告各 rank 是否相等、各次是否相等及相对 FP32 和的最大绝对误差。
3. 同一进程还回放 176 个 BF16 单位矩阵投影组成的计算对照，以及每两次投影插入一次归约的组合图。查看 `compute_ms`、`combined_ms` 以及两者的差 `added_ms`。三张图都验证整数结果。只在同机两次对照方向一致时优先复测更快模式。数值不稳也要保留结果并继续排查。不能将连续归约或组合图的差值直接从完整模型 step 中扣除。参见[双 DIE 实例](comm-graph.md)。
4. 真实引擎默认使用 `--hccl-mode inherit`。可用相同镜像、相同并行布局与采样参数，分别传入 `--hccl-mode aiv` 和 `--hccl-mode default`。前者设置 `HCCL_OP_EXPANSION_MODE=AIV`，后者只移除这个变量。一次 run 内的所有组使用相同配置。旧镜像需重建。检查 `summary.json` 的 `hccl_env`、`summary.operators.md` 的 reduce、整步与贪心重放。环境值只能证明请求了该配置，算子实际走哪条路径仍需结合 trace 判断。

```bash
# 保持两次运行使用同一镜像。以下用 EP8 的原生、QB 两组来隔离通信影响。
image="dsv41-8rank:comm-$(git rev-parse --short HEAD)"
common=(--version 0.35 --offline --image "$image" --profiles native-ep,fast-qb-ep)
./bench8.sh build "${common[@]}"
for mode in inherit aiv; do
  ./bench8.sh run "${common[@]}" --hccl-mode "$mode" --diagnose --operators \
    --output "runs/ep8-$mode-$(date +%Y%m%d-%H%M%S)"
done
```

若 `inherit` 已经是 AIV，把上述循环的 `aiv` 换成 `default`。变更通信模式后需重新验证贪心输出、拒绝采样与精度。

## 逐算子计时和反馈

完成下方设备、模型与镜像检查后，可直接运行以下两组命令。需要已设置 `MODEL_DIR` 和 `DEVICES`。A3 使用 `--soc a3`，A2 使用 `--soc a2`。每次选择新的输出目录。离线使用本地已预载的 0.35 openEuler 基础镜像。

```bash
OUT="runs/ep8-$(date +%Y%m%d-%H%M%S)"
./bench8.sh --soc a2 --version 0.35 --offline --output "$OUT" \
  --profiles native-ep,fast-qb-ep,fast-qb-stream-ep,fast-qb-wo-stream-ep,fast-qb-wo-stream-aux-ep,fast-qb-wo-stream-aux-w8-ep \
  --diagnose --operators --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"

OUT="runs/tp8-$(date +%Y%m%d-%H%M%S)"
./bench8.sh --soc a2 --version 0.35 --offline --output "$OUT" \
  --profiles native,fast-qb,fast-qb-wo,fast-qb-wo-nz,fast-qb-wo-nz-draft,fast-qb-wo-nz-draft-aux,fast-qb-wo-nz-draft-aux-w8 \
  --diagnose --operators --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"
```

- `--rank-trace` 额外开启 `--operators`，在独立请求采集八个 rank，原始数据分开写入 `raw/rank0` 到 `raw/rank7`。预留足够空间。各长度的 `ranks.json` 和摘要记下 88 个区间，含逐段最大时间、各 rank 的平均间隔与平均归约时间。[计算口径与局限](tail-910.md#怎样看负载差和通信)。
- `--record-routes` 仅适用于草稿图。各组在额外请求中按层记录专家负载。默认反馈只包含均值和一致性状态。索引在各层各区间独立重新编号。原始 `routes.json` 留在本地。仅对仓库固定公开提示词、得到单独批准且所有 rank 一致时，可用 `python3 deploy/ascend/feedback.py --run "$OUT" --round "$ROUND" --route-profile "$PROFILE"` 生成独立回放包。禁止传出业务路由。
- `--operators` 默认关闭，需要本版或更新的镜像，标签为 `io.dsv41.operators=1`。每组正式计时及可选的 `--diagnose` 结束后，各输入长度另发一个 96 token 请求。默认仅 rank 0 采集 Level0 NPU 数据。引擎退出后在同一容器中解析，避免守护进程再启动子进程。原始文件保留在对应组的 `operators/<长度>/raw/`，预留足够磁盘空间。
- `summary.operators.md` 只列固定的组名、指标和数值，便于回传。每组的 `operators/<长度>/summary.json` 留在内网，`by_name` 提供每个算子的平均调用次数、每次耗时和每步累计耗时。脚本核对跨步的 40 层主干和 3 层草稿，按时间和持续时长去掉可识别的 HCCL 重复记录。内核耗时可能重叠，包含空隙的设备周期与正式的未插桩平均 step 也可能有差别。
- 稳态算子序列恒定时，`position_medians_ms` 按每个位置的设备执行时间取中位数后求和。只有命中已校验的原生或 Q_B 序列且阶段覆盖可验证时，才会给出与 Track F、MIX 对应的近似分组和各阶段的起点间隔。序列无法识别时为 `unsupported`，继续保留算子汇总。表中的缺项不按零处理。
- 每轮反馈写明代码版本、镜像、W2 K、配置、各长度的 mean/P95、实际 TPS、接受长度、折算 TPS、贪心一致性、GSM8K 进度和首次出错原因。附 `summary.operators.md` 及 `summary.json` 内 `diagnostics` 的事件均值即可。正式速度以未插桩数据为准。对外反馈前检查内容，勿发送原始日志、trace、权重、敏感地址或凭据。
- 单个候选失败时保留失败组和已完成的结果。例 `./bench8.sh report --output "$OUT" --profiles native-ep,fast-qb-ep` 可复核这两组。若只有设备 profiler 不兼容，可去掉 `--operators` 保留 `--diagnose`。正式组运行参数保持一致。

## 1. 运行前确认设备与模型

1. 使用 Linux、Bash、Python 3.9+、Docker 和已装好驱动的昇腾节点。宿主机脚本只用标准库。先用 `npu-smi info` 和 `npu-smi info -m` 确认已分配的设备、可用 HBM 和拓扑。A2 上用 8 张 910B3。双 DIE 的 A3 上用 8 个逻辑设备，通常对应 4 张卡。若节点有 16 个逻辑设备，选同一通信域的 8 个。脚本不申请设备，也不停止其他任务。
2. 在本地准备完整的 [1017](https://www.modelscope.cn/models/chiro2001/DeepSeek-V4.1-Flash-1017-w4a8-Ascend) 或 [1214](https://www.modelscope.cn/models/x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend) 目录。下载文件约 490 GiB，保留分片再重组时另留约 200 GiB。主机 DRAM 需容纳约 206 GiB 的 INT8 Engram 及 scale，另为驱动、载入临时内存和进程留出余量。检查 `free -h`、`df -h /dev/shm`、容器内存与锁页限制。
3. 设置模型根目录和允许使用的逻辑设备。模型文件必须能通过挂载的目录访问。不要只挂载指向外部缓存的软链接目录。

```bash
export MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend
export DEVICES=0,1,2,3,4,5,6,7
npu-smi info
df -h "$MODEL_DIR" /dev/shm
free -h
```

若只有 `.part-XX-of-06`，先核验来源并执行发布方提供的重组脚本。若两张表已重组，只需校验现有表。完整发布目录可先执行 `sha256sum -c SHA256SUMS`，约需顺序读取 490 GiB。下列命令保留原分片。

```bash
(
    set -e
    cd "$MODEL_DIR/engram_int8"
    bash reassemble_engram_weights.sh
    sha256sum -c WEIGHTS.sha256
)
```

模型顶层应包含 `config.json`、分词器、`quant_model_description.json`、分片索引、主干、MTP 和视觉权重。保留 `optional/quarot.safetensors` 和 `engram_int8/`。脚本只读挂载模型，全部实验均关闭 Hugging Face 联网和使用统计，不会下载权重或自动执行模型目录里的脚本。

## 2. 选镜像并一键运行

**A2 与 A3 都使用 vLLM-Ascend 0.35 的 openEuler 镜像。** 对应的上游 vLLM 为 0.35.0，vLLM-Ascend 为 [0.35.0rc1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc1)。按 [Quay 发布标签](https://quay.io/repository/ascend/vllm-ascend?tab=tags)区分芯片，参考上游 [A2 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.35.0rc1/Dockerfile.openEuler) 与 [A3 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.35.0rc1/Dockerfile.a3.openEuler)。首次切换到 openEuler 时请重新构建，确保 `plan.json` 中的 `base_image` 和硬件匹配。

| 检测结果 | 默认基础镜像 | 默认组装镜像 |
|---|---|---|
| 910B 系列 / A2 | `quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler` | `dsv41-8rank:a2-openeuler` |
| 910_93xx、9382、910C / A3 | `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler` | `dsv41-8rank:a3-openeuler` |

有权访问基础镜像仓库时，直接执行以下命令。默认动作 `all` 会检查本地模型、拉取基础镜像、构建算子、做独立的八路 HCCL 测试、依次启动两组引擎，再汇总结果。构建上下文仅含显式列出的源码、脚本和许可文件。

```bash
./bench8.sh plan --version 0.35
./bench8.sh --version 0.35
```

无外网节点若已预载准确的基础镜像，执行以下命令。将示例标签替换成内网实际名称。若内网已保留官方镜像名，省略 `--base-image`。

```bash
# 根据实际节点任选一条
./bench8.sh --offline --soc a2 --base-image registry.example.org/ascend/vllm-ascend:v0.35.0rc1-openeuler
./bench8.sh --offline --soc a3 --base-image registry.example.org/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler
```

- `plan` 不调用 Docker。若设置了 `MODEL_DIR` 或 `--model`，会核验模型配置、全部 47,232 个专家矩阵的 W4A8 类型、MTP、Engram、旋转文件、索引、各文件头和长度。1017 和 1214 的发布索引分别指向 90、83 个文件。完整性仍以发布方校验和为准。
- 自动识别依次读取 `npu-smi` 的设备和板卡信息。型号模糊或混合时，核实后用 `--soc a2` 或 `--soc a3` 配合 `--devices`。容器内仍会核对 8 个实际设备的型号。
- `--version 0.35` 对应表中两个标签。可用 `--version v0.35.0rc1` 指定精确版本。通过 `--base-image` 或 `BASE_IMAGE` 提供完整镜像引用时原样使用该引用，须自行确认内网镜像来自对应的 openEuler 版本。基础镜像需与目标芯片及 CPU 架构匹配，并包含 vLLM、vLLM-Ascend、CANN 编译工具和 HC-pre 源码头文件。
- `--offline` 要求本地已有基础镜像，构建时禁用网络并关闭拉取。运行时使用已检查的镜像 ID，容器共享主机网络和 IPC，供本机多进程与 HCCL 使用。程序以离线 LLM API 调用引擎，不启动 HTTP 服务。
- 默认通过 Docker 的 `ascend` runtime 挂载设备，未注册时使用指定设备文件和只读驱动目录。可显式指定 `--runtime ascend` 或 `--runtime manual`。不使用特权容器。默认不开启模型远程代码，仅当已审核本地模型代码且明确需要时传 `--trust-remote-code`。

## 3. 分步执行和最短验证

如需在其他同架构主机构建镜像，使用 `build --soc a2` 或 `build --soc a3`。构建不需要模型。运行机已有组装镜像时，直接从 `check` 或 `run` 开始。以下命令假定运行机的 Docker 已预载 A2 官方基础镜像。

```bash
./bench8.sh build --soc a2 --offline --image dsv41-bench:a2-openeuler
./bench8.sh check --image dsv41-bench:a2-openeuler
./bench8.sh run --image dsv41-bench:a2-openeuler --lengths 128 --tokens 128 --repeat 1
```

`check` 在已组装镜像中检查设备、模型、版本、HCCL 和 TP8 专家下投影。每次 `run` 也会先执行相同检查。HCCL 用独立的 8 个进程对 BF16 的 5×5120 和 6×5120 数据做 all-reduce，每个元素的目标和为 36。失败就停。短测用于排错，保留默认长度和重复次数再报告性能。

**核对 W4A8 专家下投影。** 含 TP8 路由专家的组合会在检查阶段的独立进程里运行 [W2 探针](../runner/w2pad910.py)。A2 和 A3 都按实测选择。检查 `check/done.json` 和 `summary.json` 的 `tp8_w2_k`，并与每组 `done.json` 的 `w2_k` 对照。

- `288` 表示 CANN 支持原始分片。探针会检查全部 36×5120 个输出。
- 若 CANN 明确报告 GroupedMatmul 的 K 必须整除 64，且补零至 320 后逐值校验通过，则选择 `320`。同机所有 TP8 路由专家组都采用相同处理，包含 `native`。交接时写明“原生算子，W2 补零”。每个 rank 约多用 1.20 GiB 常驻显存，另有临时激活。检查 `inspection.json` 中 8 个 rank 的 `w2_pad.layers` 均为 43，且 `rows` 非空。不要把它与未补零机器的原生组直接比较。
- 仅选择带 `-ep` 后缀的组时跳过 TP8 探针，`tp8_w2_k` 为 null，EP8 的 `w2_k` 固定为 2304。其他错误、数值不匹配或权重布局检查失败会停止执行。见[兼容性实测](tp8-w2-pad.md)。

完整对照建议使用以下命令。已有 A2 组装镜像时直接复用。A3 换成自己的镜像名。输出目录由程序创建，传入的目录必须尚不存在且位于模型目录之外。

```bash
OUT="$PWD/runs/tp8-$(date +%Y%m%d-%H%M%S)"
./bench8.sh run --image dsv41-bench:a2-openeuler --output "$OUT" \
  --profiles native,fast,native-ep,fast-ep \
  --lengths 128,2048 --tokens 512 --repeat 3 --context 8192
./bench8.sh report --output "$OUT"
```

| 组别 | Attention | 路由专家 | 本仓库接入的优化 |
|---|---|---|---|
| `native` | TP8 | TP8 | 原生算子，必要时仅 W2 补零 |
| `fast` | TP8 | TP8 | KV 写入、slot 计算、QKV 合并投影和后处理、mHC |
| `fast-qb` | TP8 | TP8 | 在 fast 上融合 Q_B 投影与部分 RoPE |
| `fast-qb-wo` | TP8 | TP8 | 在 fast-qb 上替换 Wo_A、Wo_B 两个 BF16 本地投影 |
| `nz` | TP8 | TP8 | 仅替换主干 T6 的 384 个 W4A8 路由专家 |
| `fast-qb-wo-nz` | TP8 | TP8 | 在 fast-qb-wo 上增加与 nz 相同的主干路由专家 |
| `nz-draft` | TP8 | TP8 | 在 nz 上增加草稿 T5 的 128 个 W4A8 路由专家 |
| `fast-qb-wo-nz-draft` | TP8 | TP8 | 在 fast-qb-wo-nz 上增加草稿 T5 的路由专家 |
| `fast-qb-wo-nz-draft-aux` | TP8 | TP8 | 在 fast-qb-wo-nz-draft 上增加辅助算子与分档图 |
| `fast-qb-wo-nz-draft-aux-w8` | TP8 | TP8 | 在上一组增加 W8A8 共享投影 |
| `native-ep` | TP8 | EP8 | 无 |
| `fast-ep` | TP8 | EP8 | 与 fast 相同 |
| `fast-qb-ep` | TP8 | EP8 | 与 fast-qb 相同 |
| `fast-qb-wo-ep` | TP8 | EP8 | 与 fast-qb-wo 相同 |
| `stream-ep` | TP8 | EP8 | 只替换 AllGather 下的 W4A8 主干和草稿本地专家 |
| `fast-qb-stream-ep` | TP8 | EP8 | 在 fast-qb-ep 上启用 stream-ep |
| `fast-qb-wo-stream-ep` | TP8 | EP8 | 在 fast-qb-wo-ep 上启用 stream-ep |
| `fast-qb-wo-stream-aux-ep` | TP8 | EP8 | 在 fast-qb-wo-stream-ep 上增加辅助算子与分档图 |
| `fast-qb-wo-stream-aux-w8-ep` | TP8 | EP8 | 在上一组增加 W8A8 共享投影 |

默认测试 `native,fast`。每组独立加载完整权重。除明确选择 NZ 或 stream-ep 专家的组以外，主干和草稿路由专家均走 vLLM-Ascend W4A8。所有组都保留真实路由。每组固定 BS=1、DSpark K=5、真实拒绝采样、主干 T6 图和默认草稿 T5 图、Engram 主机内存卸载。禁用前缀缓存和反分词。输入是可复现的公开示例文本，按实际分词器生成指定长度的 token 序列，不使用业务数据。

### A2 的 EP8 路由专家对照

如果已经在 0.35 A2 上跑通过 `fast-qb-ep`，优先用同一版本的模型和基础镜像复测以下三组。只替换路由专家的成对结果看 `comparisons.fast-qb-stream-ep_vs_fast-qb-ep`。相对原生的整体增益看 `comparisons.fast-qb-stream-ep`。需要测 Wo 时追加 `fast-qb-wo-stream-ep`，避免同时变更两个变量。

```bash
OUT="$PWD/runs/stream-ep-$(date +%Y%m%d-%H%M%S)"
./bench8.sh --soc a2 --version 0.35 --offline --output "$OUT" \
  --profiles native-ep,fast-qb-ep,fast-qb-stream-ep \
  --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
./bench8.sh audit --output "$OUT"
```

- [EP8 专用路径](ep8-worker.md)要求 8 个连续专家分区，40 层主干各持 48 个完整专家，3 层草稿各持 16 个。A2 使用 v0.35.0rc1-openeuler。仅 `native-ep,stream-ep` 时镜像后缀为 `-stream-ep`，带 fast 时为 `-full-stream-ep`。复用镜像需有 `io.dsv41.stream-ep=1`。这些组不使用 TP8 的 K=320 补零和 PTO 扩展。
- 只在 vLLM-Ascend 0.35 的 `AllGatherCommImpl` 下替换本地计算，通信方法不变。0.35 在 A2 单机 8 路的常规路径会选择 AllGather，启用其他融合策略时请查运行日志。A3 的小批量 EP 可能选 MC2。此时用 `native-ep,fast-qb-ep` 测原路径，或测下节纯 TP8。禁止将没有进入自研算子的回退组计为收益。
- 组内 `done.json` 应有 `stream_ep=true`、`w2_k=2304`。所有 rank 的 `inspection.json` 需通过主干和草稿的加载验证。在 `requests.jsonl` 中核对 `details[].hooks.stream_ep.target` 与 `.draft`，`owners` 为仅含该 rank 的列表，`validated` 与 `seen` 分别等于 40 层或 3 层。图模式的 `captured` 也要覆盖全部对应层。实际启用组的任一检查失败都要留存日志。

### 纯 TP8 的路由专家对照

先跑下列对应机型的一行。预载第 2 节的 0.35 openEuler 基础镜像后，使用 `--offline` 保证构建过程不联网。短测只用于检查能否加载并捕图。保留 `--profiles native,nz`，删除最后三个短测参数后再测正式数据。

```bash
# A2，v0.35.0rc1-openeuler
./bench8.sh --soc a2 --version 0.35 --offline --profiles native,nz --lengths 128 --tokens 128 --repeat 1
# A3，v0.35.0rc1-a3-openeuler
./bench8.sh --soc a3 --version 0.35 --offline --profiles native,nz --lengths 128 --tokens 128 --repeat 1
```

如果两组贪心输出相同、8 个 rank 的 40 层全部通过检查，再跑组合对照。脚本会自动识别 A2 / A3。

```bash
./bench8.sh --version 0.35 --offline --profiles native,nz,fast-qb-wo,fast-qb-wo-nz
```

- 单测 `native,nz` 时组装镜像名在第 2 节默认名后加 `-nz`，仅编译路由专家。含 fast 系列和 NZ 的镜像加 `-full-nz`，可以复用到其他组。分开 `build` 和 `run` 必须使用相同的 `--profiles` 或显式指定含所需组件的 `--image`。旧镜像缺少 `io.dsv41.nz8=1` 时需重新构建。默认两组不依赖 PTO 头文件。
- [NZ 路由专家](tp8-nz-worker.md)要求 CANN 中存在 `pto/pto-inst.hpp`、支持 dav-2201 的 bisheng 和匹配的 torch_npu 头文件。主干只接管 TP8 的 T6、Top6、384 专家、SiLU 上限 10、ModelSlim 逐通道量化。默认保留草稿原生实现。每个 rank 加载时对每层做两组逐值检查，无需常驻第二份专家权重。
- 核对 `done.json` 的 `nz8` 为 true。8 个 rank 的 `inspection.json` 和 `requests.jsonl` 中分别看 `nz8`、`details[].hooks.nz8`。每次实测的 `validated`、`t6`、`captured` 都必须为 40，`widths` 必须与本机 `tp8_w2_k` 相同。若不满足，保留日志，勿将结果标为加速成功。
- 先看 `comparisons.nz` 和 `comparisons.fast-qb-wo-nz_vs_fast-qb-wo`，再看相对 native 的 `comparisons.fast-qb-wo-nz`。A3 单 DIE 路由专家结果不包含共享专家、通信或调度，A2 和八路完整引擎需要分别实测。

### 可选的草稿专家对照

先验证主干的 `native,nz`，再测 [T5 NZ](tp8-nz-draft.md)。以下两条按需选择。第一条只比较专家，第二条同时测投影组合。

```bash
./bench8.sh --version 0.35 --offline --profiles native,nz,nz-draft
./bench8.sh --version 0.35 --offline --profiles native,nz-draft,fast-qb-wo-nz,fast-qb-wo-nz-draft
```

- 镜像名后缀为 `-nz-draft` 或 `-full-nz-draft`。复用镜像时确认 `io.dsv41.nz5=1`。原有 `nz`、`fast-qb-wo-nz` 只替换主干，EP8 不使用这两个 NZ 实现。
- 新组的 `done.json` 必须同时有 `nz8=true` 和 `nz5=true`。除主干检查外，在 8 个 rank 核对 `inspection.json` 的 `nz5.validated=3`。在每次请求的 `details[].hooks.nz5` 中核对 `validated=3`、`t5=3`，`widths` 与主干一致。草稿图开启时还需 `captured=3`。缺层时保留日志，不将回退结果报告为加速。
- 对照 `comparisons.nz-draft_vs_nz` 或 `comparisons.fast-qb-wo-nz-draft_vs_fast-qb-wo-nz` 隔离草稿的变化，并与同轮 `native` 核对贪心摘要。只有组名带 `aux` 时启用分档图。

### EP8 按核数选专家排布

先用 `wo-check` 验证设备的累加顺序。已设置 `MODEL_DIR`、`DEVICES` 时，下面的命令只运行 EP8。若只想先判断能否启动，指定 `--profiles fast-qb-wo-core-ep`，单组没有可报告的加速比。

```bash
OUT="runs/ep-core-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--offline --version 0.35 --profiles native-ep,fast-qb-ep,fast-qb-wo-core-ep
      --kernel-cores auto --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
      --context 8192 --memory 0.90 --diagnose --operators)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
```

1. 每个 rank 需要 48 个连续归属的主干专家、16 个草稿专家和 AllGather 通信。检查 `summary.json` 的 `expert_grids`，按 rank 记录 physical、effective、grid 和 target、draft。W2 保留完整 K=2304。检查 `wo_native_fallback` 和 `diagnostics` 再解释收益。
2. T6 主干和 T5 草稿的 W1、W2 分别应有 40+3 次，共 86 次 `lx_ep8_gemm`。L2048 在 C1/C2 全部通过时还要检查 8 次 `lx_sparse_gather`。草稿图的五个 bias 采样位置都须覆盖。详见[选型和裁剪测试](core-grid.md)。
3. 将 `--profiles` 和后面的组名一起换成 `--suite core-ep`，可以加测 `fast-qb-wo-add-ep`。它与新组的差别还包括稀疏索引复用、C2 和草稿采样。要单独比较专家分块，在同镜像、同通信配置下对 `fast-qb-wo-core-ep` 再跑一次 `--kernel-cores 24` 或 `20`，用不同目录保存。

### 分页注意力预检与回退

在启动八卡引擎前可先用一张空闲设备检查跨页 T5、T6、C1、C2。使用与正式测试相同的 0.35 openEuler 基础镜像，单独编译分页核，无需启动 vLLM 引擎或初始化通信。在 A3 将 `--soc a2` 换为 `--soc a3`。

```bash
set -o pipefail
./bench8.sh paged-check --soc a2 --version 0.35 --offline --devices 0 \
  --model "$MODEL_DIR" --timeout 3600 | tee "paged-check-$(git rev-parse --short HEAD).log"
```

指定 `--model` 或设置 `MODEL_DIR` 时，容器只读挂载模型，按索引仅读取 43 个注意力 sink 张量。在一张卡上依次模拟 8 个 rank 各自的 8 头切片，Q 和 KV 使用与加载预检相同的随机输入。输出只含计数与差异位置等诊断信息。确认 `PAGED_SUMMARY` 中 `source=checkpoint`、`ranks=8`、`checked=93683712`、`rejected=[]`。不提供模型且未设置 `MODEL_DIR` 时测合成数据，期望 `source=synthetic`、`ranks=1`、`checked=12140544`。两种模式都覆盖 T5 跨页用例和两种稀疏图。单卡预检不能代替真实八卡的重放及精度测试。

若出现差异，单卡探针在汇总后返回非零。保存 `PAGED_SUMMARY` 和对应的 `PAGED_CHECK` 行。若仅有有限值不一致，八卡引擎仍可按下面的规则运行。设备错误、缺失权重或非有限值需先排查。

重新组装镜像即可生效，无需调大误差阈值。每个 rank 用已加载的 sink 逐值对照 CANN。若出现有限值差异，日志会打印 `LX_PAGED native fallback`。仅该 rank 的对应路径改用原生注意力和原生逆旋转。形状、类型、非有限值和设备错误仍会中止。C1 或 C2 的短前缀与长稀疏图一起切换。

1. 在 `summary.json` 查 `paged_native_fallback[组名]` 和按 rank 排序的 `paged_paths[组名]`。将每个回退 rank 的 `native`、`rejected` 连同 Wo 覆盖、canary 及 greedy replay 一起反馈。各请求路径必须一致。含回退的耗时只能用于比较整组配置。
2. 例如仅 T5 校验失败时，该 rank 应有 `native={"t5":3}`、`t5=0`、`t6=2`、`c1=20`、`c2=18`、`checked=3932160`。逆旋转融合组应有 `inverse=40`。T6 主干的稀疏计数不变。另三个路径 T6、C1、C2 各覆盖 2、20、18 层。
3. 下文所有分页核计数均以对应路径全通过为前提。L2048 使用复用时，C1 贡献 5 次 gather 和 15 次复用，C2 贡献 3 次 gather 和 15 次复用。若某路径切回原生，从 rank 对应的计数中扣掉整条路径，勿把 rank 0 轨迹当成全部八卡的覆盖结果。

### EP8 共享专家与路由专家并行

已完成 `fast-qb-wo-core-ep` 的机器可用 `--suite overlap-ep` 对比共享分支调度。必须重编组装镜像。原来的 `--suite adaptive` 和 `--suite core-ep` 保留串行路径。

```bash
OUT="runs/overlap-ep-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--offline --version 0.35 --suite overlap-ep --kernel-cores auto
      --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --diagnose --operators)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
```

1. 先检查所有 rank 的 `hooks.share8.overlap=43` 及 `hooks.share8.add=43`。每层的辅助流只运行本地 W8A8 分支。归并核等待两路结果，最后仍由引擎在主流上完成归约。
2. 在 `summary.operators.md` 核对每轮 `shared_records_per_cycle=172`。辅助流累计时长 `shared_side_ms` 与主流重叠的部分 `shared_concurrent_ms` 都包含排队，不能当作 step 净收益。若采样没有识别出完整依赖，保留原始时间线复核。
3. 对比 `fast-qb-wo-overlap-ep` 和同一轮的 `fast-qb-wo-core-ep`。如果只测这两个组，可以显式传 `--profiles fast-qb-wo-core-ep,fast-qb-wo-overlap-ep`。触发校验异常时保留原始日志并回到串行组。

### 64 GiB 设备的显存核对

在 `summary.json` 的 `profiles.<组名>.<输入长度>.memory_by_rank` 核对 8 个 rank。旧的 `peak_gib` 仍是框架分配峰值的最大值。新字段 `peak_allocated_gib` 与 `peak_reserved_gib` 记录对应 worker 到该请求结束的累计峰值，后面的长度可能继承先前峰值。`device_total_gib` 和 `min_sampled_device_free_gib` 来自请求完成同步后的设备查询。后者只取该长度各次请求结束时的最小空闲量，无法覆盖请求中间的临时峰值。缺少某个接口时相应字段会省略。不要将预留量与已分配量相加，或者直接用设备容量减框架峰值推断实际余量。

完整配置需确认 Engram 仍在主机，记录上下文上限、KV 配额、W2 补零、通信模式和启动期间内存。按[每个 rank 的权重拆分](https://github.com/chiro2001/dsv41-910-latency/blob/ddfd79e58705a84d5ed9a31c78638794eed7b142/docs/bandwidth-plan.md)估计，仅路由专家含校正项，TP8 K320 与 EP8 分别为 34.635 与 32.646 GiB。

### 纯 TP8 分核对照

已设置 `MODEL_DIR`、`DEVICES`，且本机有 0.35 openEuler 基础镜像时执行。该套件不启用 EP。A2、A3 可自动识别，沿用前文的镜像覆盖方式。新组需要重建，核对镜像标签 `io.dsv41.tp-overlap=1`。不要另开框架的共享专家多流开关。

```bash
set -euo pipefail
OUT="runs/overlap-tp-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--offline --version 0.35 --suite overlap-tp --kernel-cores auto
      --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --context 8192
      --memory 0.90 --diagnose --operators)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"
```

1. 检查 `check/done.json` 和实际组名。K=320 时比较同构建的 `native`、`fast-qb`、`fast-qb-wo-core-dq` 和 `fast-qb-wo-overlap-dq`。K=288 时保留原生宽度，最后两组由 `fast-qb-wo-add` 取代。本轮未测分核，记录这一点即可。卡时有限且已知 K=320 时，可把 `--suite overlap-tp` 换成 `--profiles fast-qb-wo-core-dq,fast-qb-wo-overlap-dq`，此时仅评价分核增量。
2. 并行组 `done.json` 中应有 `tp_overlap=true`。每个 rank 应有 `hooks.share8.overlap=43`、`add=43`。核对 `summary.json` 中每个 rank 的 `expert_grids`，按 W1、W2、共享上投影、共享下投影顺序，20 块预期为 18、20、2、2，24 块为 18、24、6、5。另查分页和 Wo 回退。
3. 正常的并行时间线上每轮有 40 次 `lx_nz_tri`、40 次 `lx_share_limited_up` 和 40 次 `lx_share_limited_down`。主干和草稿分别有 40 和 3 次带共享加法的归并。辅助流记录应为 `shared_records_per_cycle=132`。未识别完整顺序时，保留原始轨迹排查。不要把重叠区间再加到 step。
4. 回传两个长度的 mean、P95、实测 TPS、接受长度、固定 4.661 折算、显存峰值及可用的分段数据。先同布局核对贪心、重放、同种子摘要与接受计数，再评价分核和累计收益。与 EP8 比较时区分各自原生基线，精度抽查仍走原协议。保留 `--suite overlap-ep` 对照。

实现和双分片测量见[专家分核实验](core-grid.md#纯-tp8-分核并行)。

### TP8 按核数选专家排布

先用本机 0.35 openEuler 基础镜像运行 `wo-check`。下面的命令会重新编译镜像，本地有基础镜像时用 `--offline`。允许使用预先设置的 `SOC=a2` 或 `SOC=a3`，也可自动识别。

```bash
OUT="runs/core-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--version 0.35 --offline --suite core --kernel-cores auto
      --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --diagnose --operators)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
```

1. `check/done.json` 的 `tp8_w2_k=320` 时，依次跑 `native,fast-qb,fast-qb-wo-reuse-dq,fast-qb-wo-core-dq`。K=288 时，自动改用 `native,fast-qb,fast-qb-wo-add`。后者未启用新分块。已有 W2 预检结果且卡时紧张，可将 `--suite core` 改为 `--profiles native,fast-qb,fast-qb-wo-core-dq`，仅测 K320 的三组。
2. 旧组 `fast-qb-wo-reuse-dq` 固定采用 W1 与 W2 各 24 块。新组 `fast-qb-wo-core-dq` 在 20 核配置下分别使用 18、20 块，在 24 核配置下复用旧组。24 核上两组相同，可作为重启波动对照。`--kernel-cores 20` 或 `24` 仅强制新组主干两个专家矩阵的分块，不改变设备资源限制或其他算子的选型。
3. 回传 `summary.json` 中 `expert_grids` 的每个 rank、`wo_native_fallback`、`wo_paths`、短贪心和重复贪心、P95、接受长度和固定 4.661 吞吐。20 核配置下 `w1_mode=32,w2_mode=10`，24 核配置下 `w1_mode=12,w2_mode=3`。若快组回退，记录哪些投影受影响。开启 `--diagnose` 后，任一组长短贪心重放不稳定都不能报告已验证的加速。
4. 关注 `summary.operators.md` 的路由 W1、W2、主干专家与共享专家的完整区间、归约、草稿输入与采样。单算子总时长包含并行工作，不能直接加到设备周期上。按[测量范围](core-grid.md)区分 24 核上测试 20 块的结果和物理 20 核实测。

### TP8 复用测试

这组需 8 个逻辑设备、W4A8 每通道 1214 配置、T6 主干、T5 图草稿和 TP8 非 EP。使用第 2 节的 v0.35 openEuler 镜像与已设置的 `MODEL_DIR`、`DEVICES`。脚本按设备自动选择 A2 / A3，也可以传入 `--soc a2` 或 `--soc a3`。沿用已有 `--suite` 的选组规则，**只有显式传入新组名才会构建和运行复用路径**。

```bash
set -euo pipefail
git rev-parse HEAD
OUT="runs/reuse-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--offline --version 0.35 --profiles native,fast-qb,fast-qb-wo-add-dq,fast-qb-wo-reuse-dq
      --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --context 8192 --memory 0.90
      --diagnose --operators)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"
```

- 确认 `check/done.json` 中的 `tp8_w2_k=320`。如果原生支持 K=288，改用 `--suite tp8`，保留原生布局。旧镜像没有 `io.dsv41.reuse=1` 时用上面的 `all` 重建。
- 在新组 `done.json` 核对 `reuse=true`。检查每个 rank 的 `requests.jsonl` 中 `details[].hooks.reuse`，应为 `w1_mode=12`、`bias_steps=[0,1,2,3,4]`、`c2_rope=[6]`。还需 `boundary910.piece=39` 和 `paged910.gathers=8, reused=30`。这些值描述图捕获和元数据命中。L128 的短前缀图不执行全部稀疏读取。
- 在 L2048 的独立轨迹核对每步 38 次 `lx_paged_sparse`、8 次 `lx_sparse_gather`、40 次 `lx_nz_resident`、39 次 `lx_roll_piece`，并记录 HCCL 时间。与 `fast-qb-wo-add-dq` 配对隔离本轮变化，和 `fast-qb` 配对校准收益，和 `native` 配对看累计收益。报告两个长度的均值、P95、实际 TPS、平均接受长度、折算 TPS 和贪心摘要。
- 任何组与原生组贪心不一致时保留原始结果，按下文跨轮流程排查。草稿偏置改变的是采样执行方式，还需对照相同种子请求的输出摘要与接受计数，按原精度协议复核。未通过前只报告时延观测。内核变化和独立数值检查见[复用实验](tp8-reuse.md)。

### 增量验证

只有[本轮任务](agent-next.md)明确要求多组真权重回归时才用下列流程。示例加载模型六次。日常先复用历史结果并做无权重测试。按授权设置 `MODEL_DIR`、`DEVICES` 和本地 0.35 openEuler 镜像。A3 用 `--soc a3`，也可省略 `--soc` 自动识别。

```bash
set -euo pipefail
git rev-parse HEAD
SUITE=adaptive
OUT="runs/${SUITE}-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
args=(--soc a2 --version 0.35 --offline --suite "$SUITE" --diagnose --operators
      --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --context 8192 --memory 0.90)
./bench8.sh plan "${args[@]}"
./bench8.sh all "${args[@]}" --output "$OUT"
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"
```

| 选项 | 实际执行顺序 |
|---|---|
| `--suite layout` | 仅测 `fast-qb-wo-tail-dq,fast-qb-wo-tail-ep`。K=288 时第一组改为 `fast-qb-wo-add`。用于筛选，缺同布局原生组 |
| `--suite tail-ep` | `native-ep,fast-qb-wo-overlap-ep,fast-qb-wo-tail-ep` |
| `--suite tail-tp` | `native,fast-qb-wo-overlap-dq,fast-qb-wo-tail-dq`，K=288 改用 `native,fast-qb,fast-qb-wo-add` |
| `--suite tail` | 先 tail-ep 后 tail-tp，详情见[位置查表和输出合并](tail-910.md) |
| `--suite adaptive` | `native-ep,fast-qb-ep,fast-qb-wo-core-ep,native,fast-qb,fast-qb-wo-core-dq`，K=288 时仅末组改为 `fast-qb-wo-add` |
| `--suite core-ep` | `native-ep,fast-qb-ep,fast-qb-wo-add-ep,fast-qb-wo-core-ep` |
| `--suite overlap-tp` | `native,fast-qb,fast-qb-wo-core-dq,fast-qb-wo-overlap-dq`，K=288 时采用 `native,fast-qb,fast-qb-wo-add` |
| `--suite overlap-ep` | `native-ep,fast-qb-ep,fast-qb-wo-core-ep,fast-qb-wo-overlap-ep` |
| `--suite ep8` | `native-ep,fast-qb-ep,fast-qb-wo-add-ep` |
| `--suite tp8` | `native,fast-qb,fast-qb-wo-add-dq`，探针确认原生 K=288 时第三组自动改为 `fast-qb-wo-add` |
| `--suite both` | EP8 三组再接纯 TP8 三组。两种布局各自比较 |

`--suite` 随提交选择候选，和固定清单 `--profiles` 二选一。记录 `plan.json` 的 `revision`、`build_profiles` 和探针后的 `profiles`。镜像只为可能用到的功能编译。只有完成 W2 探针后才能确定纯 TP8 的最终清单。显式指定 `-dq` 且 K=288 时仍会报错，不会换组。加载、捕获或逐值校验有一项失败，请保留失败组的首个错误与各 rank 覆盖，按下面的中间组定位。只需复核成功的组时用 `./bench8.sh audit --output "$OUT" --profiles 已完成的组名列表`，不要合并不同版本的结果。

重点回传完整候选和本轮同布局的两个对照，包含 mean、P95、接受长度、实际和折算 TPS、贪心重复是否稳定、首个不同 token 的位置，以及 `summary.operators.md` 的分段和热点。诊断和时间线采集在正式计时之后。保留原生对照不一致的观测值，单独列出通过的配对。

**需要拆分增益时**，下面的清单按分列、分页、稀疏、逆旋转、加法逐项增加。

```bash
OUT="runs/paged-ep8-$(date +%Y%m%d-%H%M%S)"
./bench8.sh --soc a2 --version 0.35 --offline --output "$OUT" \
  --profiles native-ep,fast-qb-ep,fast-qb-wo-fused-wkv-ep,fast-qb-wo-paged-ep,fast-qb-wo-sparse-ep,fast-qb-wo-inverse-ep,fast-qb-wo-add-ep \
  --diagnose --operators --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
./bench8.sh audit --output "$OUT"
cat "$OUT/summary.operators.md"
```

纯 TP8 更换输出目录，组名改为 `native,fast-qb,fast-qb-wo-fused-wkv,fast-qb-wo-paged`。W2 的自动探针确认 physical K 为 320 时，可在同一轮末尾加 `fast-qb-wo-paged-dq,fast-qb-wo-sparse-dq,fast-qb-wo-inverse-dq,fast-qb-wo-add-dq`。K=288 时加 `fast-qb-wo-sparse,fast-qb-wo-inverse,fast-qb-wo-add`。两种布局分别保留本轮原生组。若分列组启动失败，先用下表的 fused 组隔离原因。按第 1 节保留检查记录。

| 组名 | 继承的配置 | 本组增加的计算 |
|---|---|---|
| `fast-qb-wo-fused-ep` | `fast-qb-wo-stream-aux-w8-ep` | 两个 mHC 融合投影 |
| `fast-qb-wo-fused-wkv-ep` | `fast-qb-wo-fused-ep` | 两层 Engram WKV 按输出列分给八个 TP rank |
| `fast-qb-wo-fused` | `fast-qb-wo-nz-draft-aux-w8` | 两个 mHC 融合投影 |
| `fast-qb-wo-fused-wkv` | `fast-qb-wo-fused` | 两层 Engram WKV 按输出列分给八个 TP rank |
| `fast-qb-wo-paged-ep` | `fast-qb-wo-fused-wkv-ep` | 分页 SWA 和短上下文 C1/C2 |
| `fast-qb-wo-paged` | `fast-qb-wo-fused-wkv` | 同上，路由专家改用 TP8 |
| `fast-qb-wo-paged-dq` | `fast-qb-wo-paged` | 纯 TP8 K=320 主干 mHC 门控顺带为 W4 和 W8 生成输入与尺度 |
| `fast-qb-wo-sparse-ep` | `fast-qb-wo-paged-ep` | 使用原生 Top-K 的索引与有效长度，替换长上下文 C1/C2 的稀疏注意力 |
| `fast-qb-wo-sparse` | `fast-qb-wo-paged` | 同上，纯 TP8 |
| `fast-qb-wo-sparse-dq` | `fast-qb-wo-paged-dq` | 同上，纯 TP8 K=320 并保留双量化 |
| `fast-qb-wo-inverse`，以及同名加 `-ep` 或 `-dq` | 同后缀 `fast-qb-wo-sparse` | 43 层主干与草稿的逆旋转合入注意力输出 |
| `fast-qb-wo-add`，以及同名加 `-ep` 或 `-dq` | 同后缀 `fast-qb-wo-inverse` | 共享专家下投影同时加上路由输出，保留 BF16 中间舍入 |
| `fast-qb-wo-stream-aux-w8-wkv-ep` | `fast-qb-wo-stream-aux-w8-ep` | 仅加 Engram 分列，便于隔离 mHC 收益 |
| `fast-qb-wo-nz-draft-aux-w8-wkv` | `fast-qb-wo-nz-draft-aux-w8` | 仅加 Engram 分列，便于隔离 mHC 收益 |

1. 新建镜像。融合组要求 `io.dsv41.boundary=1`。分列组要求 `io.dsv41.wkv=1`。从 W8 组起算，A3 裁剪测得附加常驻约 0.489 GiB 和 0.085 GiB/rank。真实权重和编译缓存的峰值以本机检查为准。
2. 融合组启动时使用加载后的权重验证 mHC 五项输出、量化和投影。请求中 8 个 rank 的 `hooks.boundary910` 下，`qa` 的 `ready/captured` 应为 39/39，`gate` 为 43/43。查看 `mhc_qakv_kernel_ms` 和 `mhc_gate_kernel_ms`。区间表把融合投影计入 mHC。请把 mHC、QKV、routing 三项合看，避免重复累计。
3. 分列组自动探测 BF16 累加顺序，不能直接指定 A3 的 3712 列。在 8 个 rank 查看 `hooks.engram_tp8` 的 `widths` 一致，`ready/active/captured/live_checks` 均为 2。任一层逐值核对或真实 AllGather 失败时，保留失败日志，先比较前面已完成的组。
4. 记录各组 mean、P95、真实接受长度、归一化 TPS 和精度。若贪心不一致，仍保留观测值与算子表。对原生组也检查重复稳定性，避免根据一次哈希变化判定某个提交引入数值错误。
5. 分页组镜像要求 `io.dsv41.paged=1`。每个 rank 在加载完成后使用本地 43 层的注意力 sink 和随机 Q、KV 对照 CANN。确认 `hooks.paged910` 中 `checked=4177920`，`t6=2,t5=3,c1=20,c2=18`。这些计数表示捕获覆盖。独立短请求的设备时间线每步应有 5 次 `lx_paged_swa` 和 38 次 `lx_paged_prefix`。L2048 应为 5 次 SWA 和 38 次原生 `SparseFlashMlaVllm`。保留 `paged_swa_kernel_ms`、`paged_prefix_kernel_ms`、`smla_kernel_ms` 和 `smla_interval_ms`。分档图跨界时只在上界覆盖全部可见压缩键的图内启用对应核。
6. 双量化仅支持已补齐的纯 TP8，要求镜像 `io.dsv41.dual=1`。检查 `hooks.boundary910.dual` 的 `mode=4,routed=40,shared=40`。与同轮 `fast-qb-wo-paged` 比较，主干每层少两次独立量化，保留三层草稿原量化。K=288 跳过带 `-dq` 的组，保留探针结论。
7. 稀疏组要求新镜像标签 `io.dsv41.sparse=1`。每个 rank 的 `hooks.paged910` 还要有 `sparse_c1=20,sparse_c2=18,sparse_checked=3735552`。在 L2048 时间线中每步应有 38 次 `lx_sparse_gather`、38 次 `lx_paged_sparse`、5 次分页 SWA、零次 `SparseFlashMlaVllm`。保留 `paged_gather_kernel_ms`、`paged_sparse_kernel_ms` 和包含两者的 `smla_interval_ms`。短输入的独立 64 输出采样应仍走分页前缀，正式 512 输出请求会在生成途中跨档。若加载后的逐值检查失败，保存首个失败的 ratio、长度、位置和差值，回退到同布局的分页组。

8. 逆旋转要求 `io.dsv41.inverse=1`、每 rank 的 `hooks.paged910.inverse=43`。相对同布局的 sparse 组，每步少 43 次独立逆旋转，索引器仍会调用旋转核。
9. 加法融合还要求 `io.dsv41.shared-add=1`、每 rank 的 `hooks.share8.add=43`。主干和草稿共 43 次共享下投影应走融合分支。对照同后缀 inverse 组的专家区间和独立 Add 次数，归约路径保持一致。

### 同轮比较共享专家

路由专家和共享专家采用不同的权重格式。名称带 `w8` 的两组只改共享专家 W8A8，路由专家仍为 W4A8，其他参数继承同布局的 aux 组。若此前已经完成分项测量，本轮按以下两组清单分别运行即可。沿用本文开头的镜像、计时与诊断选项。

- EP8 选择 `native-ep,fast-qb-wo-stream-aux-ep,fast-qb-wo-stream-aux-w8-ep`。
- 纯 TP8 选择 `native,fast-qb-wo-nz-draft-aux,fast-qb-wo-nz-draft-aux-w8`。

镜像新增 `-w8` 后缀与 `io.dsv41.share8=1` 标签，首次需要重新组装。模型加载后会为每层分别对照两种 token 数的投影、激活、尺度和输出。若布局、数值或层数不匹配，记录最早失败原因，保留 aux 对照结果。检查 8 个 rank 的 `hooks.share8` 中 `ready`、`captured`、`active` 都为 43。设备反馈表的 `shared_up_kernel_ms` 和 `shared_down_kernel_ms` 为每轮各 43 次投影累计时间。P95、真实接受长度和逐题准确率须独立反馈。

### 辅助算子与分档图

组名中含 `aux` 时仅限 `--draft graph` 和 `--context 1026..16384`，推荐默认 8192。需新建镜像或确认标签 `io.dsv41.aux=1`。若卡时有限，在每个布局内保留同轮原生组、带 Wo 的最终专家组和对应 aux 组。先跑 EP8。所有组使用相同的权重、seed 和输出长度。

- `meta910` 把原生 SMLA、QLI 和 QSLI 的元数据按长度建表。`engram910` 优化两层 n-gram 哈希。`scan910` 在采样累计概率接近阈值时回退原始前缀和。三个模块均用 Triton，保留真实拒绝采样。
- `dynamic910` 根据已有的 CPU 长度上界选择 T6 图。上界不超过 512 时，C1 和 C2 的索引全部可见。513 至 1025 仅 C2 全部可见。更长请求回到完整图。三档均保留压缩和缓存写入。对所有 rank 检查各类查表、哈希调用、两类采样补丁安装与图分档。采样实际命中看独立的 `summary.operators.md`。在 A3 裁剪测试中，L128 的短请求可见 2 次 `visible` 与 6 次 `plan_lookup`，长前缀回到完整查表。不同设备请按本机 trace 记录。
- 正式计时留意额外显存、加载耗时、长前缀完整图回退、贪心摘要和真实接受率。对候选加测 `--diagnose` 和 GSM8K。出现偏差时保留原始结果，回到没有 `aux` 的同布局对照。线上性能和精度均需八卡实测。

### 可选的 Q_B 融合对照

要单独测量[第二次查询投影与旋转融合](tp8-query.md)的效果，先设置第 1 节的环境变量并预载第 2 节对应的官方镜像。以下两条命令按实际机型选一条。它们会重建组装镜像，并在同一节点按顺序测三组。

```bash
# A2，v0.35.0rc1-openeuler
./bench8.sh --soc a2 --version 0.35 --offline --profiles native,fast,fast-qb
# A3，v0.35.0rc1-a3-openeuler
./bench8.sh --soc a3 --version 0.35 --offline --profiles native,fast,fast-qb
```

EP8 对照把组别换为 `native-ep,fast-ep,fast-qb-ep`。两种并行策略分开比较。每个命中的 Q_B 层在加载时多保留 5 MiB 预排布权重，43 层共约 215 MiB/rank。确认 `fast-qb/done.json` 中 `qb_mode` 为 9，且 `requests.jsonl` 中 8 个 rank 的 `details[].hooks.qb_rope` 和 `qb_capture` 均包含 6。若缺失，记录失败并检查 Q_B 的类型、形状和图捕获日志。

在 `summary.json` 中看 `comparisons.fast-qb_vs_fast`，EP8 则看 `comparisons.fast-qb-ep_vs_fast-ep`。先核对 `greedy_match`，再看各输入长度的 step、输出 TPS 和显存变化。融合核已通过 A3 单分片测试，A2 和两种设备上的完整八路引擎均待验证。

### 可选的输出投影对照

在与上一节相同的单机八路设备上测试 [Wo_A 与 Wo_B](tp8-wo-worker.md)。选择实际节点对应的一行，默认的 `native,fast` 两组保持不变。若卡时有限，使用 `--lengths 128 --tokens 128 --repeat 1` 先跑通，再用默认规模重新测量。

```bash
# A2，v0.35.0rc1-openeuler
./bench8.sh --soc a2 --version 0.35 --offline --profiles native,fast-qb,fast-qb-wo
# A3，v0.35.0rc1-a3-openeuler
./bench8.sh --soc a3 --version 0.35 --offline --profiles native,fast-qb,fast-qb-wo
```

- 比较 EP8 时改为 `--profiles native-ep,fast-qb-ep,fast-qb-wo-ep`。本地投影之外的通信沿用原引擎。要保留 fast 的独立结果，在 native 后插入对应的 fast 组。
- 一套 Wo 权重每层约 18 MiB，43 层约 774 MiB/rank，另有 Q_B 的约 215 MiB/rank。T6 和 T5 选择不同的权重排布时会多占显存。限于静态权重、单个本地分组、未量化 BF16 Wo_A 和 Wo_B。加载时探测 T6、T5 的累加顺序，每层每个形状各用两组输入逐值检查。无法匹配时只让相应的层、形状和投影走原生。非有限原生参考或错误的元数据会报错。
- 核对 `done.json` 的 `wo8` 为 true。在 `summary.json` 中回传 `wo_native_fallback` 和 `wo_paths`，后者按 rank 排列。完整命中时主干 `a6,b6` 各有 40 层，图模式草稿 `a5,b5` 各有 3 层，且不含 `native`。有回退时记录对应的 rank、形状和层数，仅比较实际运行的整组性能。更大的输入和不匹配的步长走原生路径。
- 先看 `comparisons.fast-qb-wo_vs_fast-qb` 的贪心检查和 step 变化，再看相对 native 的结果。EP8 对应键为 `fast-qb-wo-ep_vs_fast-qb-ep`。单 DIE 测试没有覆盖完整模型和通信，不能作为八路验收数据。

## 4. 验收、复核和交接

1. 查看终端打印的 `Output` 目录。未指定时位于 `runs/`。记录 `plan.json` 中的版本、设备、镜像 ID 和模型元数据摘要，核对 `check/done.json` 的芯片、HCCL 和软件版本。元数据摘要不等于整模型校验和。
2. 每组查看 `inspection.json`、`canary.json`、`requests.jsonl` 以及 `done.json`。检查 8 个 rank 的主干和草稿权重布局、实际回放图以及 `details[].hooks`。hooks 为启动、捕获和执行时观察到的输入长度集合，不代表逐步调用次数。脚本拒绝缺 rank、错误图、缺计数器和 fast 插件未命中的记录。
3. 预热是同一段 128 输入、64 输出、temperature=0 的贪心请求。将其输出 token 的 SHA-256 按相同并行配置配对。摘要不同则对照失败，不给出该组加速比。摘要相同只说明这个样本一致，正式精度验收仍需独立评测。单独运行 fast 时无法检验配对结果。
4. 正式测量默认 temperature=1、top_p=1、seed 从 77 逐次递增，强制生成指定长度。不同组用相同提示和种子，真实接受长度可能不同。每组报告每个输入长度下的样本数、平均值、P50、P95、最慢平均 rank、PyTorch 峰值、TTFT、接受长度、实测和折算 TPS。
5. 交接时保留 `summary.json`、`plan.json` 和 `check/done.json`。仅在内网留存 `engine.log` 和 `command.txt`，其中可含设备和挂载路径。按内部规则脱敏后再分享。按输入长度分别给出最佳实测 decode TPS 和最低平均 step 的组别，附上对应的 P95 与接受长度。二者可能来自不同组。

| 字段 | 口径 |
|---|---|
| `mean_ms`、`p50_ms`、`p95_ms` | 同一请求相邻 T=6、K=5 的 `execute_model` 入口间隔，去首尾各 3 个间隔后合并 rank 0 样本。8 个 rank 各自统计，避免重复记样。包含调度影响 |
| `decode_tps` | 各请求输出数减首个 token 后求和，除以首末 token 时间差之和 |
| `e2e_tps` | 总输出 token 数除以 `LLM.generate` 总耗时，包含预填充 |
| `mean_tokens_per_step` | 1 + 实际接受的草稿 token 总数 / 草稿轮数 |
| `normalized_tps` | 4661 / 平均 step 毫秒。只用于统一 4.661 接受长度下的换算 |

### 跨轮排查贪心漂移

在仓库根目录运行 `python3 deploy/ascend/canary.py --profile native-ep "$ROUND0" "$ROUND1" "$OUT"`，参数是各轮包含 plan.json 的目录。该脚本只读本地 JSON，兼容旧轮次。只在设备系列、模型元数据、输入和 seed 一致时比较。返回的类别编号只在该次调用内有效。

- `warm_and_rechecks` 依次表示首次 128→64 和同实例两次重复。仅有一个样本时 `stable` 为空。同实例不一致时，先重新测原生组，保留差异。
- 新镜像在贪心请求结束后保存 64 个输出前缀摘要。数字从 1 起。跨轮首处分歧看 `first_difference_from_run_1`，组间看 `comparisons.*.first_different_token`，同实例看 `diagnostics.*.first_unstable_token`。旧镜像没有前缀记录时无法反推分歧位置。
- 对外只反馈位置和类别号。前缀摘要保留在受控环境，不能用于判定语义正确性。当前报告还会检查对应的原生组。两个候选相互一致但同时偏离原生时，不报已验证加速。

### 可选的重复贪心校验与主干、草稿分段计时

需要定位时延或排查贪心输出差异时，在**新一轮**测量加上 `--diagnose`。A2、A3 通用，默认关闭。使用本版脚本构建镜像，复用旧镜像时需要 `io.dsv41.diagnose=1`。每组正式计时结束后，在同一引擎卸载前单独执行诊断请求，无需再次加载权重。以下示例使用第 1 节的 `MODEL_DIR`。

```bash
OUT="$PWD/runs/ep-diag-$(date +%Y%m%d-%H%M%S)"
./bench8.sh --soc a2 --version 0.35 --offline --diagnose --output "$OUT" \
  --profiles native-ep,fast-qb-ep,fast-qb-stream-ep \
  --lengths 128,2048 --tokens 512 --repeat 3 --seed 77
./bench8.sh audit --output "$OUT"
```

1. 每个输入长度用同一 seed 重复两次 64 token 的贪心请求，另对照 128 输入的预热请求。各组内结果不稳定时看 `diagnostics.<组>.unstable_lengths`。同一并行方案组间不匹配时看 `comparisons.<对照>.different_lengths`。有差异的对照不报告加速比。通过这些检查仍需独立评估模型精度。
2. 每个正式输入长度再跑一次 96 token 的请求，使用正式温度和起始 seed。只有这次采集 NPU 事件。正式的 step、P95、接受长度、TPS 均不含这些请求。每组原始诊断存放在 `diagnostics.json`，汇总见 `summary.json` 或审计文件的 `diagnostics.<组>.event_times.<长度>`。旧结果不能补算缺失的设备事件。
3. 优先回传各组每个长度的 `samples` 和 `ranks[0]`。五个连续区间依次为本轮开始到主干图、主干图回放、两图间隔、草稿图回放、草稿图结束到下一轮开始，字段为 `before_target_ms`、`target_graph_ms`、`between_ms`、`draft_graph_ms`、`after_draft_ms`。若使用 `--draft eager`，第 4 段为完整的 `draft_propose_ms`。五段之和为该 rank 诊断请求的 `cycle_ms`。
4. 这些时间由当前 NPU 流上的事件界定，可能含其他流的等待。图内可包含集合通信，图外也有投影、采样及调度工作。请勿将图外时间当成通信耗时，也不要将各 rank 结果相加。正式时延只看 `profiles` 下的 `mean_ms`。

### 离线分解由哪些因素带来输出 TPS 变化

用最新仓库读取旧的结果目录，兼容 `5c0ddd3` 保存的 EP8 日志。以下操作只需要 Python 标准库，完全不加载模型，不用 Docker 或 NPU。将 `OUT` 指向含 `plan.json` 的目录。按需选择已完成的组。

```bash
./bench8.sh audit --output "$OUT" --profiles native-ep,fast-qb-ep
./bench8.sh audit --output "$OUT" --profiles native,nz
```

每次生成单独的 `audit-<组别>.json`。不传 `--profiles` 时复核计划中的全部组，输出 `audit.json`。不修改原 `summary.json`。也可将新版 `deploy/ascend/report.py` 单文件放到旧版的 `deploy/ascend/` 下，另存为 `audit.py`，使用 `python3 deploy/ascend/audit.py --output "$OUT"`。审计 JSON 不包含模型路径、提示、生成内容或摘要值。

- 在 `profiles` 下按长度查看 `requests`，每个 seed 的 step、P95、接受计数和实际 TPS 都单列。`acceptance_rate` 为接受数 / 提议数，范围为 0 至 1。`mean_tokens_per_step` 包含主模型的一个 token，K=5 时上限为 6。
- 在 `comparisons` 对应长度中查看 `step_wins` 和 `per_seed`。`output_matches` 是正式请求中输出 token 摘要完全一致的请求数。温度大于零时，该计数只用于分析不同采样轨迹。温度为零时会额外核对全部正式输出，任一不一致即屏蔽该组加速比。
- `decode_factors` 的三项**相乘**等于实测 TPS 的新旧比值。`step_factor` 是基线平均 step 除以候选平均 step，`length_factor` 是每轮产出的新旧比，`timing_factor` 是其余比值。最后一项包含去头尾的 step 统计与首末 token 墙钟口径差、请求长度截断和聚合权重等，无法据此推断通信时长。固定 4.661 时只看 `normalized_gain_pct`。
- 贪心不符时输出文件仍会落盘，命令返回非零，`failed_comparisons` 列出失效对照。即使两个候选互相一致，只要与本次选中的同布局原生组不符，也不输出它们之间的加速比。复核时始终带上对应原生组。完整性或图覆盖校验失败时需先补齐数据。

## 5. 失败处理

- **镜像构建失败**。检查宿主架构、镜像的 CANN 环境、`bisheng`、`g++` 和 `hc_pre_cube_compute.h`。若镜像只带运行时，可单独用 `./bench8.sh --offline --native-only --image dsv41-native:local` 先做原生基线。该镜像没有 fast 算子。
- **设备不可见或 HCCL 失败**。先检查 `check/engine.log`、设备拓扑、驱动、容器 runtime、`/dev/shm` 和节点 HCCL 配置。仅修正自己已分配的设备。不要绕过 8 rank 预检。
- **A2 上 Engram 注册或锁页失败**。核实内存、锁页限制、驱动与 0.35 A2 镜像配套情况。确认使用 A2 镜像，检查 Engram 表的完整性。保留错误栈，不要缩短词表、关闭 Engram 或切换 dummy 权重来填充报告。
- **主干或草稿图失败**。先确认相同参数的原生组。仅草稿图不兼容时另起一个输出目录，给同一轮基线和优化组同时加 `--draft eager`。该结果单列，不能混合 graph 数据。主干图始终要求 T6。
- **HBM 不足或加载超时**。检查每个设备的空余内存、主机内存、权重存储吞吐。缩短测试上下文时需满足最长输入 + 输出 + 6 不超过 `--context`。默认 `--memory 0.90`，按实际情况调整，并在所有对照项保持一致。每个容器默认超时 7200 秒，可通过 `--timeout` 调整。
- **某个 fast 插件未命中或结果不一致**。检查出错组的 `engine.log`、`inspection.json`、`requests.jsonl`，确认运行时 API、实际权重形状和 `hooks`。完整运行中途失败时，用 `./bench8.sh report --output "$OUT" --profiles native` 复核已完成的原生组，结果单独写入 `summary-native.json`。不要以原生组结果冒充优化组。
- **只有 CPU 的开发节点**。在仓库根目录运行 `python3 -m unittest discover -s deploy/ascend -p test_bench8.py`。测试会模拟 Docker、HCCL 和 vLLM，用于验证流程与报表逻辑，不能提供硬件性能数据。
