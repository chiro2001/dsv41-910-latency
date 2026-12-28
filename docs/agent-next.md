# 当前任务 · A2 与 A3 各测八个设备

**A2 按现有顺序完成 04P、04Q。04Q 通过校验后优先验证 04S 单核。A3 八路保持暂停。** 已完成的项目不因拉取新版本而重复执行。

## A3 · 任务 05

**暂停 05A 至 05F，等待明确的恢复指令。** 设备后来空闲、代码更新或 A2 完成都不触发自动重试。保留现有准备工作和失败记录，不启动设备测试或后台轮询。重新获准后，按 [A3 八路验收](paired-a3.md)复核设备分配和占用，复用已准备的镜像与元数据，从缺少的独占对照开始。

## A2 · 任务 04

1. 保留已启动或已完成的任务。先拿到 [04Q 融合核](quick-ep8.md#04q-直接合并元数据)对照。如尚未启动 04P 且 04Q 已排队，可直接跑 04Q。04O 仅留作拆分对照。对已有结果用 [CPU 汇总](quick-ep8.md#已有八路结果的-cpu-汇总)，不重新运行。
2. 若 [04R 联合回放](quick-ep8.md#04r-输入和元数据联合回放)已启动则正常结束，保留结果。若尚未启动，04Q 通过逐步校验后先运行 [04S 单核](quick-ep8.md#04s-一次发射完成输入准备)，04R 暂缓。04Q 算子校验失败时请保留首个错误和最后的 PREPARE 记录，暂停依赖相同元数据的 04R 和 04S。区分逐步校验与最终输出，每一项都要记录。
3. 复用 04H 镜像、设备次序、节点放置、通信设置。04Q 设 `export PREP_MODE=fused`，04S 设 `export PREP_MODE=single`。每组只运行一次，使用新轮号执行[共用命令](quick-ep8.md#04p-运行命令)。单次 dummy 引擎内完成校验、配对和主机诊断。无需重建或加载真实权重。若已有独立的八路轨迹采集计划且镜像含 operators，可将其合并到同一次 04S，见[额外采集](quick-ep8.md#可选的成对轨迹)。否则不开启 profiler。
4. 先记两种长度的均值、P95、接受长度、每对差值、输出与计数一致性，再看同一步同一 rank 上 inputs、tables、metadata 的总时长。联合图在 inputs 提交，单看 metadata 会高估收益。若最慢 rank 的主机耗时缩短而整步不变，按未加速记录。保留现有失败记录，不因后续版本变化重复计时。

若 off 均值明显漂移，保留每个种子的 AB、BA 顺序和逐对差值。用 CPU 汇总脚本同时记录两组最慢 rank 分布、主机用时及各阶段的缺页和切换。不要从一次慢基线推算正常配置的速度。

### 已有轨迹的补充核对

**先查 #87 第二次收集前的空段。** 已观察到同一配置连续多步由相同 rank 最晚到达。核对同一步慢、快两个 rank，在 `_plan_lookup` 后每个 `_slot_pair` 的 CPU 调用、入队、实际发射和设备起点。用同一进程的关联号及流信息，保留 #80 和其他 rank 对照。区分主机提交滞后、队列等待和设备依赖。没有主机轨迹时只描述可见任务的空段。不能把该空段和其他 rank 在同一次通信里的等待相加。先核实与未开启 profiler 的正式运行是否同一现象。

[图间元数据对照](quick-ep8.md#图间元数据的单设备对照)供单独安排的合成实验使用，不自动触发设备任务。保留既有分工，避免重复运行。04N 结果见[单设备记录](micro-910.md#910b3-的-20-网格复测)。该单设备对照无需加载模型。

### 以下为 04 的历史排查步骤

**04E 交换对照**　保留系统缓存和当前机器配置，不执行 `drop_caches`、迁页、重注册现有模型内存或新的权重加载。先用 CPU 完成下方 04C 两次栈切换的复算。若已完成默认与绑核的四次对照，先在本地补齐慢 rank 的 `registered_pair`、`uva_recheck`、`local2m`、`graph2m_end`，以及三项锁页状态。再按[交换 CPU 节点](quick-ep8.md#04e-交换-cpu-节点)做无模型交叉对照。若已执行过，请直接复用。

**04C 图间空段定位**　让已启动的锁页和绑核对照继续运行。同步用 CPU [复算两次栈切换](quick-ep8.md#04c-两次栈切换)，复用原生 dummy 的八路 CSV。优先记录慢 rank 和一个先到 rank 的空段前后算子、平均时长、最大时长。已有数据不足时注明缺项即可。无需重采、构建或加载权重。

**04C 补充对照**　先完成当前单组诊断和本地分析。若锁页拷贝在图内依然很慢，特别是慢 rank 在变化，卡空闲后优先做[锁页与 CPU 亲和性](quick-ep8.md#04c-锁页与-cpu-亲和性)。先测继承配置下两种分配方式。能核实拓扑再做 CPU 亲和性对照。无需加载模型，无需重建镜像，不开启新的全量测试。

**若 dummy 也出现持续慢步**　继续已有的主机对照和单组诊断。在已有诊断进程的慢步期间可并行取一次 [CPU 等待样本](quick-ep8.md#已有容器的主机等待)。不改配置，不影响已经完成的结果。若没有合适的进程，跳过此项。无需因此重新启动。

**当前先做本地 profiler 分析**　见 [04C 的分析步骤](quick-ep8.md#04c-本地-profiler-分析)。完成已启动的进程，复用保存的请求、设备事件、CSV 和时间线。若没采过，先判断 dummy 能否复现。仅在可复现又缺少证据时，补采一个 dummy 组。保留两种长度。暂停新的真实权重加载。顺带核对已有日志里的 Engram 存储类型和每 rank 容量，见 [主机路径对照](quick-ep8.md#04c-主机路径对照)。[工作线程计时](quick-ep8.md#主机与设备分别计时) 随下一次正常重建生效，无需为它重跑。

**04 补充**　已完成 04A 的设备无需再跑整套。若看到锁页拷贝抖动，先完成正在跑的 04B，再执行 [04C 主机路径对照](quick-ep8.md#04c-主机路径对照)。沿用 04B 已有镜像和计时数据。此项只用基础镜像，不再加载模型，不变更服务器配置。先记录 04B 的每组耗时和对照结果，再决定是否需要权重。

**可以与上述工作并行**　用 [CPU 复算](quick-ep8.md#复算已有记录) 补上 03A 双组和已完成 04B 的首尾时长，一次即可。保留已有结果，切勿因此重建镜像或重跑。若 04B 仍在进行，先取 03A，04B 完成后用新版简报即可。

**当前执行[任务 04](quick-ep8.md)。** 已启动的同镜像原生对照正常完成，复用已有通信数据。暂缓尚未开始的 03C 及单独的评测加载。先运行免编译、无权重的 `quick-check` 和有针对性的单算子，再做八卡 dummy。真实权重留给定位和验收。以下 03 供复查已有记录。

## 历史任务 03 · EP8 候选

03A 性能、03B 通信、03C 重放与精度的旧命令仅供已有结果复核。新一轮按 04 执行，拉到提交不自动重复整套测试。

## 03A · 先出一组，再跑原生对照

首选 `fast-qb-wo-overlap-ep`。以 L128、L2048 的平均 step 等权选组。这个配置保留八路通信，主干和草稿都使用 EP8，路由专家 W4A8 与共享专家并行。单分片、双分片上的实验核不在本轮启用。第二组是同镜像的 `native-ep`。两组只做必要的通信预检、算子校验、热身 canary 和正式计时。**先给第一组观测值，不等原生组、重放或精度结果。**

- 只使用获准且空闲的同机 8 个 910B3 设备和已核验的完整 1214 W4A8 权重。按[八卡指南](agent-bench8.md)先核对设备、拓扑、主机内存、共享内存、Engram 和镜像。没有空闲设备时只做计划与已有结果的离线检查。不要停服务或挪用设备。
- 统一 BS=1、DSpark K5、T6 主干与 T5 草稿图、真实拒绝采样、Engram 主机卸载。W2 为 K2304。使用 20 核专家网格及原生归约。禁用额外诊断、路由采集与 profiler。
- 若已有同一执行代码、同配置的正式结果，先核对并复用。原生对照必须与候选来自同一计划和同一镜像。跨目录比较只记观测值。若只来得及加载一次，用 `--profiles fast-qb-wo-overlap-ep` 替换下面的 `--suite first-ep`，单组结束查看 `summary.json`，无配对。

在仓库根目录用 Bash。预设 `MODEL_DIR`、`DEVICES` 和新整数轮号 `ROUND`。已核对基础镜像、构建版本和功能标签的现成镜像可通过 `BENCH_IMAGE` 指定。否则使用本次独立镜像名，缺少时离线构建一次。先核对计划中的组序和参数。

```bash
set -euo pipefail
umask 077
: "${MODEL_DIR:?1214 权重目录}" "${DEVICES:?已分配的八个设备}" "${ROUND:?新整数轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
BASE=quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler
OUT="runs/ep8-03a-r$ROUND"
[[ ! -e "$OUT" ]]
common=(--soc a2 --version 0.35 --offline --base-image "$BASE" --devices "$DEVICES")
model=(--suite first-ep --kernel-cores 20 --draft graph --hccl-mode inherit --sum-method native
       --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --temperature 1.0
       --context 8192 --memory 0.90)
if [[ -n ${BENCH_IMAGE:-} ]]; then
  docker image inspect "$BENCH_IMAGE" >/dev/null
else
  BENCH_IMAGE="dsv41-8rank:a2-ep8-03-$(git rev-parse --short HEAD)-r$ROUND"
fi
args=("${common[@]}" "${model[@]}" --image "$BENCH_IMAGE")
env -u MODEL_DIR ./bench8.sh plan "${args[@]}"
if ! docker image inspect "$BENCH_IMAGE" >/dev/null 2>&1; then
  ./bench8.sh build "${args[@]}" --build-jobs "${BUILD_JOBS:-8}"
fi
BENCH_ID=$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")
printf '03A output=%s\n' "$OUT"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --output "$OUT" || status=$?
printf '03A exit=%s\n' "$status"
```

快报在启动原生组前打印，标志为 `FIRST_EP`。同目录的 `summary-fast-qb-wo-overlap-ep.json` 保留首组数据。可在另一个终端设置相同的 `OUT` 和 `ROUND`，直接导出首组。两组完成后再导出同轮审计。以下命令均不加载模型。

```bash
python3 -B deploy/ascend/feedback.py --run "$OUT" --profiles fast-qb-wo-overlap-ep \
  --brief --round "$ROUND" --assessment observe
# 两组都完成后
python3 -B deploy/ascend/feedback.py --run "$OUT" --brief --round "$ROUND" --assessment observe
```

- 每组记录构建、加载秒数、八个 rank 的专家网格、Wo / paged 回退，按输入长度分别列 step 样本数、mean、P50、P95、真实 decode tok/s、平均接受长度、折算 tok/s（4661 / mean_ms）和峰值显存。核对 T6、T5 全图及两长度各 3 次、每次生成 512 个 token。
- `greedy_match=null` 表示缺同轮基线。`greedy_replay_match=null` 表示未测重放。03A 只给观测值。canary 不一致时保留非零退出和失败标记。检查、启动、算子或资源失败时停止后续有相同障碍的加载，记录首个失败组、阶段和错误类型，仅导出完成组。不要覆盖或重跑整个目录。

## 03B · 卡间通信

先检查同配置已有八路 `summary.operators.md` 和各组 `operators/<长度>/ranks.json`。缺失时可在 03C 同次采集。对 L128 和 L2048 分别记录 88 个归约边界、主干与草稿注意力和 FFN 的平均间隔合计、逐段最大间隔与均值差、平均归约时长，以及各 rank 最慢次数。归约包含等待，不把差额重复相加。另列词表收集、共享流和重叠量。诊断周期与正式 step 分开。

如缺少同环境下的八路 ABBA 对照，核对[单机对称组网和 AIV 适用条件](agent-bench8.md#无权重八路通信对照)。条件不满足则跳过。使用上面的 `common` 和独立轮号，无需权重。

```bash
: "${COMM_ROUND:?通信轮号}"
[[ "$COMM_ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
COMM_OUT="runs/ep8-03b-r$COMM_ROUND"
env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --comm-world 8 --output "$COMM_OUT"
python3 -B deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 --round "$COMM_ROUND"
```

报告实际展开顺序、每轮 88 次连续归约的均值和 P95、穿插计算的增量、跨 rank 与跨轮一致性。通信探针不更改整模归约，也不用于推算整模性能。

## 03C · 重放、八路归因和 GSM8K-200

已有同构建、同参数配对诊断时只复核。否则在 03A 完成、设备空闲且有足够磁盘空间后，用原镜像另跑一次配对，最多两次模型加载。沿用上面的 `args` 和新轮号。若仅测了 03A 单组，先保留首组观测值，机时足够时将 `args` 中的选组参数恢复为 `--suite first-ep` 再做完整配对。测量结束后才采集重放、设备事件和八路 Level0 轨迹。

```bash
: "${DIAG_ROUND:?诊断轮号}"
[[ "$DIAG_ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
[[ "$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")" == "$BENCH_ID" ]]
DIAG_OUT="runs/ep8-03c-r$DIAG_ROUND"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --diagnose --rank-trace \
  --output "$DIAG_OUT" || status=$?
printf '03C exit=%s\n' "$status"
python3 -B deploy/ascend/feedback.py --run "$DIAG_OUT" --brief --round "$DIAG_ROUND"
```

只完成一组时给最后一条命令加 `--profiles <已完成组>`。核对同长度贪心重放、首个分歧位置、同种子输出和接受计数，保留 `failed_comparisons`。对比 target、draft、图间间隔和 03B 所列指标。未通过重放或 canary 的速度只作观测。

沿用已有获准的 GSM8K-200 评测程序与固定题序，复用有效结果。没有配对数据时按同构建、同 EP8 参数各评一次，官方 8-shot chat、温度 0、最多输出 512 token。按既有 `####` 提取和数值归一规则对比两组正确数、同题翻转及解析失败数。缺题集或评测程序时标记待测。以下命令只附上已完成评测的计数，不运行评测或改变数值审核结果。

```bash
python3 -B deploy/ascend/feedback.py --run "$DIAG_OUT" --brief --round "$DIAG_ROUND" \
  --gsm8k "native-ep=${NATIVE_CORRECT:?原生正确数}/200" \
  --gsm8k "fast-qb-wo-overlap-ep=${FAST_CORRECT:?候选正确数}/200"
```

仅保留审核后的数值摘要。原始日志、轨迹、设备信息、题目、生成内容和权重留在测量端。完成后停止，未测项单列，不循环。
