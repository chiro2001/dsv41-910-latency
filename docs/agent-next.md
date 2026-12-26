# 八卡实测任务和结果回传

内网执行者每次更新仓库后先读此页。通用环境、模型和回滚步骤见 [Agent 指南](agent-bench8.md)。此页给出本轮增量。相同任务和相同构建已有结果时，复用已完成的组，不重复加载模型。

## 当前任务 02E · 无权重测归约精度和速度

**本轮完整模型新增加载次数为 0。** 正在跑旧任务的机器保持现有进程，保留其结果。只补尚未完成的测试。**不要运行 `all`、`run`、`--suite both` 或精度回归。** 每次拉取后按本页的任务编号、变更路径和已有结果选择最小测试集。不要因提交号变化就全量重建、重跑六组。文档或导出程序变动只需离线处理。

| 优先级 | 设备与工作 | 何时执行 |
|---|---|---|
| P0 | CPU，复用已有六组输出，先导出本轮数据和结论 | 已有结果尚未回传时立即做 |
| P0 | 八路，无权重，独立测 88 次归约及其与计算交错的成本 | 每种机器和通信环境建立一次基线，通信策略变化再补 |
| P1 | 一路，算子逐值检查和图回放 | 只测变更涉及的算子。已通过的 Wo、paged 检查不重复 |
| P2 | 一路，独立 dummy 专家权重，多层回放 | 单算子正确且稳定获益后，用同一批路由和相同核数复核 |
| P3 | 八路，真实权重，仅同布局对照与入围候选 | 只在本页点名时执行。精度和吞吐须由这一层确认 |

### 02E.1 · 仅补传通信摘要，不重新跑测试

如果本次 `--comm-precision` 的六条结果之前曾分片发送，请用这个版本从原始 `comm.json` **重新导出一份完整摘要并回传一次**。已按本节回传完整文件就跳过。不要重跑探针或重建镜像。算子和通信摘要现在省去排版空白，保留所有数字。复核时用 `python3 -m json.tool 文件名` 在本地查看，上传保持原始文件的字节和文件名。

```bash
: "${COMM_OUT:?existing precision output directory}" "${ROUND:?original round}" "${FAMILY:?a2 or a3}"
python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc "$FAMILY" --round "$ROUND"
```

在获准通道允许的大小内优先整包发送。若必须分片，核对每一片的成功回执、字节数和散列，分片从 `part000` 开始连续编号。同一片多次成功不能代表其他片也已收到。缺片时补缺即可。不可上传 `comm.json` 本身或未审阅的文件。

### P0 · 02E 只新增一次无权重通信测试

先完成或回传已有确定性对照。只在下文 AIV 适用条件已核实、确有八路授权且设备空闲的机器执行一次。沿用分配的 `DEVICES`，设置整数 `ROUND` 和设备 `FAMILY=a2` 或 `a3`。和其他测试错开，保持现有环境。无法使用 AIV 时跳过本项并反馈原因。

```bash
: "${ROUND:?set a numeric round}" "${FAMILY:?set a2 or a3}"
COMM_OUT="runs/comm-precision-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
env -u MODEL_DIR ./bench8.sh comm-check --soc "$FAMILY" --version 0.35 --offline \
  --comm-precision --output "$COMM_OUT" &&
  python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc "$FAMILY" --round "$ROUND"
```

1. 仅使用基础镜像。首个进程组依次跑 BF16 AllReduce、FP32 AllReduce、BF16 AllGather 加固定顺序 FP32 本地求和。重建进程组，倒序执行相同三种。保留全部六条，连同失败项一起回传。
2. 先看 `consistent_across_passes`，再看 `fp_ref_mismatches`、`spaced_fp_ref_mismatches`、`added_ms` 和 P95。跨 rank、重放、穿插计算、重启任一不一致时，不能作为稳定候选。精度对照的参照是 CPU 依 rank 序相加再转 BF16。参照一致也需要后续模型验证。
3. 本项只做独立探针，禁止把开关直接加到模型运行。已经跑过 40 层、尾部和前两种通信对照的组合保留原结果。后续构建继续沿用下节并行方式。

### 02D 构建方式

- 算子逻辑保持不变，无需仅为本次更新重跑已完成的组合。优先完成下面的 P0 通信对照。已测过四层且 T6 入围、尚无 40 层数据时，跳过 P1，直接运行 P2 的对应命令。
- `micro`、`build`、`all` 共用 CPU 并行编译，默认 `--build-jobs 6`，范围 1–16。TP8 micro 最多六路独立任务，EP8 最多三路。CPU 和内存充足时，后续完整镜像构建建议 `--build-jobs 8`。保留 `--micro-jobs` 作为 micro 同义选项，两个参数只选一个。共享设备上按实际配额降低并行度。出现编译进程被系统终止时先查看本机资源，改用 2 或 1 重试。
- 编译日志有 `BUILD_START`、`BUILD_DONE` 和 `BUILD_SUMMARY`。micro 反馈文件自动附带 `config.build_jobs`、`elapsed_s.build`、`elapsed_s.test`，用同一机器相同组别比较。多路只用于编译，每次仅运行一个设备基准，不并发测 TP8、EP8 或八路通信。

### P0 · 复用 02C 八路确定性归约对照

若相同环境已做过此项，直接导出已有的 `comm.json`。在八路已授权、空闲、单机对称组网且已安装 0.35 openEuler 基础镜像的机器上执行。用数字轮号设置 `ROUND`，用 `a2` 或 `a3` 设置 `FAMILY`。请勿与设备测试同时运行。

```bash
: "${ROUND:?set a numeric round}" "${FAMILY:?set a2 or a3}"
COMM_OUT="runs/comm-det-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
env -u MODEL_DIR ./bench8.sh comm-check --soc "$FAMILY" --version 0.35 --offline \
  --hccl-mode deterministic --output "$COMM_OUT" &&
  python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc "$FAMILY" --round "$ROUND"
```

保留 `inherit, deterministic, deterministic, inherit` 四次的完整对照。先看 `fp_ranks_equal` 和 `fp_replay_stable`，再比较 `added_ms`。任一模式在任一轮出现 rank 不一致，暂不把该模式用于完整引擎。测试期间不改机器的全局环境变量。

### P0 · 复用任务 02A

先按下节导出已有的完整结果，优先含 `fast-qb-wo-add-ep`、`fast-qb-wo-add-dq` 的一轮。然后在已分配且空闲的八路运行下列命令。使用本地 0.35 openEuler 基础镜像，沿用 `DEVICES`，可自动识别 A2、A3。没有八路空闲时先做 CPU 项，避免与模型跑分同时占用设备。已有相同环境的 `comm.json` 时直接复用。

```bash
COMM_OUT="runs/comm-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
env -u MODEL_DIR ./bench8.sh comm-check --version 0.35 --offline --output "$COMM_OUT"
```

按下节导出通信数据。比较 ABBA 两次的方向、均值、P95、`added_ms` 和 BF16 重放一致性。[判读方法](agent-bench8.md#无权重八路通信对照)说明了两种通信模式。八路当前不方便时，直接做 P1。请分别保留两份通信对照。

### P1 · 单卡快速筛选

A2 和 A3 分开测。在一张已分配的空闲逻辑设备上运行，沿用现场设备选择和本地 0.35 openEuler 基础镜像。脚本自动识别 A2/A3，不组装全量模型镜像，不读取 checkpoint。使用 Bash。将 `ROUND` 设置为本地记录的轮号，将 `DEVICE` 设置为这次分配的一个逻辑设备编号。已有八路 `DEVICES` 且首个设备空闲时可用 `DEVICE=${DEVICES%%,*}`。

```bash
: "${DEVICE:?set one allocated and free device}" "${ROUND:?set a numeric round}"
run_micro() {
  local suite="$1"
  shift
  local out="runs/micro-${suite}-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
  local status=0 file
  env -u MODEL_DIR ./bench8.sh micro --micro-suite "$suite" --version 0.35 \
    --offline --devices "$DEVICE" --kernel-cores auto --build-jobs "${BUILD_JOBS:-6}" --output "$out" "$@" || status=$?
  for file in "$out/micro.json" "$out/micro40.json"; do
    if [[ -f "$file" ]]; then
      python3 deploy/ascend/feedback.py --micro "$file" --round "$ROUND" || return 1
    fi
  done
  return "$status"
}
run_micro tail
run_micro tp --micro-promote overlap
run_micro ep --micro-promote serial
```

1. 新命令把同一布局的 P1 和 P2 合在一次编译中。各阶段各生成一个文件，`micro.json` 为初筛，`micro40.json` 为通过后才执行的独立四十层复测。已做过 02B 的组合不用重复。若仅有旧的四层短图且 TP8 双流方向不明确，优先补 `run_micro tp --micro-promote overlap`。优先看 T6 的 `routed_vs_cann`、`overlap_vs_serial` 和 `overlap_vs_cann_shared`。TP8 测 W2 物理 K=320，EP8 默认逐层把触及最多不同专家的分片映射到本地。两者均包含三层 T5 对照。
2. 任一路出现逐值错误，停止该路升级，保留错误位置与失败组，其他独立组可继续。若只有共享分支可疑，单独执行 `run_micro shared`。若 EP8 双流变慢，可加测 `run_micro ep --micro-owner 0`，用固定分片对照逐层最忙负载。
3. 上述三项建立一次基线。之后只补受改动影响的项，任务编号、源码和环境都没变化时跳过。测试范围和判读见[单卡微基准](micro-910.md)。

### P2 · 仅复测入围项

已生成 `micro40.json` 的组合直接回传该文件的导出包，跳过以下手工命令。手工筛选时，逐值通过后查看 `micro.json` 中 `summary.results.t6.comparisons`。只有相关比较的 `promising` 为真，才把该布局升级至 40 层主干。若路由专家有收益而双流变慢，保留串行候选，不把双流标为通过。下列两条只执行符合条件的行。

```bash
run_micro tp --micro-layers 40 --micro-samples 64
run_micro ep --micro-layers 40 --micro-samples 64
```

初筛仅使用四份独立的 W4 权重，轮换执行 40 层的不同路由。复测使用 40 份。两种模式都记录三层 T5。同一轮里检查 T5 的方向。主干四十层和草稿三层的局部变化分别保留，避免用四层时间直接乘十。结果有争议时用 `--micro-length 2048` 复核另一批路由。此阶段不验证模型接受长度或准确率。完成反馈后停止，等待新的任务编号。

### P3 · 本轮不启动

等后续任务点名布局、对照和入围组，才运行同布局的两个真实模型组。只有需要定位残差时附加 `--rank-trace --record-routes`。分阶段保留已完成结果，不为重新导出而再加载。正式放行仍需同构建基线、贪心重放、真实接受率和精度。

## 生成一份可核对的反馈

在最新仓库根目录执行。将 `OUT` 设为该轮实际结果目录，`ROUND` 为执行方使用的整数轮号。历史轮次使用实际镜像提交号，不会把导出程序的版本当成测试版本。

```bash
python3 deploy/ascend/feedback.py --run "$OUT" --round "$ROUND" --assessment observe
```

- 结果默认在 `runs/feedback/`。标准输出给出文件名、字节数和 SHA-256。文件名包含项目、设备系列、轮号、类型、UTC 时间和内容摘要前 12 位。
- 正式测试若仅因贪心配对或重放失败而返回非零，仍运行导出命令。导出程序在临时目录重新计算审计，保留不合格的配对。结果中的 `lowest_observed_step` 仅按均值排序。判断加速有效性需查 `failed_comparisons`、同布局原生对照和精度。不要删掉失败轮次。
- 遇到中途启动错误时可加 `--profiles native-ep,fast-qb-wo-add-ep`，按实际情况只列完成的组。注明未完成的组名和已脱敏错误类型。缺原生基线时不声称已验证提速。
- `--assessment` 只记录执行方建议。可选 `observe`（观察）、`retest`（复测）、`rollback`（回退）和 `review`（待复核）。该标记不会改变审计结论。
- 同一轮已经完成精度复核时，可给性能导出命令附加一个或多个 `--gsm8k 组名=正确数/总数`。仅填本轮实测，缺失时省略。它会保存在 `reported_gsm8k` 中，不改变一致性判定。
- 算子探针使用 `python3 deploy/ascend/feedback.py --micro "$OUT/micro.json" --round "$ROUND"`。先根据原始样本重算统计，只导出测量摘要。通信探针另行导出。A3 机器把下面的 `a2` 改成 `a3`。

```bash
python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 --round "$ROUND"
```

## 回传范围

1. 先在本地复核生成的 JSON。算子阶段附上布局、核数、层数、逐值状态、相对耗时和是否建议升级，其余未测项不填。完整引擎阶段再补充以下信息。保留实际步时、P95、实际吞吐、接受长度、按 4.661 折算吞吐、显存、阶段和已启用的通信诊断。另附一小段结论，写明该轮触发的回退、首次分歧位置、精度样本量和建议。没有测的项目直接注明未测。
2. 只通过项目负责人指定并批准的结果通道上传已复核的文件。导出脚本只写本地文件。上传时保留原文件名，记录成功回执 ID、文件名、字节数和 SHA-256。按轮号区分不同测试。使用通道原有的鉴权方式。
3. 不提交上传地址、鉴权信息、内部主机名、IP、绝对目录、原始日志、原始 profiler 数据、权重、输入输出文本、请求 ID 或业务路由。不要把内网原始数据作为 Git 提交、Issue 或 PR 公开。发现异常时只反馈脱敏的错误类型、发生阶段和复现条件。
