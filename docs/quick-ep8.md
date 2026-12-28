# 八卡任务 04 · 先找慢在哪一段

**当前执行 [04I 真权重验收](#04i-真权重验收)。** 04A 至 04H 供复现或排查其他环境时使用。已完成的项目无需重跑。

## 04A · 零模型加载

在仓库根目录执行。先确认已获准的八个逻辑设备均空闲。使用 0.35 openEuler 基础镜像即可，无需组装镜像。首项不编译算子。用同一批八个设备做两次，检查是否总是同一 rank 慢。记录逻辑编号顺序，仅在本地保存设备映射。不要在同机同时编译或跑其他基准。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?八个逻辑设备，以逗号分隔}" "${ROUND:?新的整数轮号}"
SOC=${SOC:-a2}
case "$SOC" in a2) GRID=20 ;; a3) GRID=auto ;; *) exit 2 ;; esac
ROOT_OUT="runs/04-r$ROUND"
[[ ! -e "$ROOT_OUT" ]]
common=(--soc "$SOC" --version 0.35 --offline)
for i in 1 2; do
  env -u MODEL_DIR ./bench8.sh quick-check "${common[@]}" --devices "$DEVICES" \
    --output "$ROOT_OUT/quick-$i" --timeout 600
done
python3 -B deploy/ascend/feedback.py --quick "$ROOT_OUT/quick-1" "$ROOT_OUT/quick-2" --round "$ROUND"
```

读取 `quick-1/quick.json` 和 `quick-2/quick.json`。每项 32 个样本，报告各 rank P50、P95、最慢逻辑 rank、最大 P50 与八卡 P50 中位数的比值，单位 μs。只有最后一项包含归约。各项的起点用一次不计时的组内屏障对齐。

| 项目 | 实际测量 | 可排查 |
|---|---|---|
| copy128m | 128 MiB 设备拷贝 | 本卡内存路径和争用 |
| h2d2m | 2 MiB 锁页主存到设备异步拷贝，非图 | 主机传输抖动，不能模拟随机 Engram 查表 |
| wo_b | 40 组独立 BF16 矩阵，6×1024 乘 1024×5120 | 每次投影用时，观察 Cube 和读权 |
| w1_6、w2_6 | EP8 本地 48 专家，6 行分给 6 个专家，8 次覆盖全部专家。CANN W4A8 GMM，W1 不含激活 | 同形状算子跨 rank 差距，和自研融合核分开 |
| reduce88 | 原生 BF16 AllReduce，81 次 T6、7 次 T5 | 整条序列总耗时，不能直接相加到引擎时间 |

若两次都是同一 rank 在独立计算上慢约 20% 以上，优先在空闲条件下检查该设备的频率、功耗限制、温度、其他负载、CPU 亲和性和 NUMA，另取中位 rank 作对照。20% 仅作排查提示。若所有计算项接近且归约偏大，先复用或补做 [03B 通信对照](agent-next.md#03b--卡间通信)，核对 HCCL 配置和链路。各 rank 整步均值相近无法排除同步等待。不要改机器配置或停止他人任务。

04A 第二项按实际慢项挑一项。专家优先用 4 份独立权重、16 个样本、同一路由重放。若只怀疑 Wo 则改用 `wo-check`。没有历史对照时保留原始数值，避免仅凭单个绝对阈值归因。

```bash
DEVICE=${DEVICE:-${DEVICES%%,*}}
env -u MODEL_DIR ./bench8.sh micro "${common[@]}" --devices "$DEVICE" \
  --micro-suite ep --micro-layers 4 --micro-samples 16 --micro-owner busy \
  --kernel-cores "$GRID" --build-jobs 8 --output "$ROOT_OUT/micro-ep"
python3 -B deploy/ascend/feedback.py --micro "$ROOT_OUT/micro-ep/micro.json" --round "$ROUND"
```

## 04B · 真实八路通信，dummy 性能筛选

先确认基础镜像实际是 A2 的 `v0.35.0rc1-openeuler` 或 A3 的 `v0.35.0rc1-a3-openeuler`。设置 `MODEL_DIR` 为 1214 W4A8 目录或对应配置目录。只需 config、量化描述、tokenizer 和 tokenizer_config 四个 JSON。可附带 chat_template.jinja 和 configuration.json。宿主机复制白名单文件到独立临时目录，容器只读挂载这份目录。没有模型分片挂载，不读取 safetensors 索引，不启用远程代码。保留全部文本层、384/128 个专家和两处 Engram 主机查询，哈希桶缩到 8192。各卡仍需初始化实际大小的专家张量。

```bash
: "${MODEL_DIR:?1214 配置目录}"
IMG="dsv41-8rank:$SOC-04-$(git rev-parse --short HEAD)"
layout=(--suite first-ep --kernel-cores "$GRID" --draft graph --sum-method native
        --hccl-mode inherit --context 8192 --memory 0.90 --lengths 128,2048
        --seed 77 --temperature 1.0)
args=("${common[@]}" --devices "$DEVICES" --model "$MODEL_DIR" --image "$IMG" "${layout[@]}")
screen=(--weights dummy --tokens 256 --repeat 2 --diagnose)
./bench8.sh plan "${args[@]}" "${screen[@]}"
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  ./bench8.sh build "${args[@]}" --build-jobs 8
fi
./bench8.sh run "${args[@]}" "${screen[@]}" --output "$ROOT_OUT/dummy"
python3 -B deploy/ascend/feedback.py --run "$ROOT_OUT/dummy" --brief --round "$ROUND"
```

候选 `fast-qb-wo-overlap-ep` 先跑，原生 `native-ep` 后跑。每组一次初始化，先计时，后用独立的短请求和设备事件做阶段诊断，无需 profiler。若已开始旧版 04B，直接完成并复用。若时间紧，先在首组完成后单独导出 `--profiles fast-qb-wo-overlap-ep`。保留 mean、P50、P95、4661/mean_ms、接受长度、网格、回退、显存。`loaded_s` 是整个 LLM 构造过程，包含权重准备、编译和图捕获。日志里单独的权重加载秒数应另记。若比较因 canary 失败，保留失败状态，独立执行导出并标记为观测值。其他错误先看对应的 engine.log。dummy 的路由、接受长度、缓存命中和实际 tok/s 与真实模型有差异。禁止用 dummy 报精度、推算真实吞吐或当作真实路由样本。

查看简报中每组的 `diagnostics.event_mean_ms`，分别比主干图前、主干图、两图之间、草稿图和草稿图后，五项之和为诊断 cycle。计时结果以正式请求为准。只有设备图偏慢时先查设备、归约和算子。图外等待大时先查主机负载和调度。所有 rank 整步均值相同仍可能是其中一个 rank 慢，其他 rank 在同步点等它。

### 主机与设备分别计时

沿用已有 04B，勿为补字段重跑。下次自然重建后，`--diagnose` 在独立的 96 token 请求里记录以下数据。旧文件保留原有设备分段。正式计时请求不采工作线程时钟。

- `diagnostics.worker.<长度>.wall_ms` 和 `thread_ms` 给出 worker 主调线程的墙钟时间和线程实际消耗的 CPU 时间。五段依次为进入执行至 T6 调用、T6 调用、两次调用之间、T5 调用、T5 返回至下次执行。各自给出全 rank 的均值和最慢 rank 的周期均值。主机与设备可并行，不能相加。线程切换会使 CPU 差分失效，此时仅保留可用 rank 的数量和墙钟数据。
- `execute_skew_ms`、`target_skew_ms`、`draft_skew_ms` 统计同一台主机每步八个 worker 到达相应入口的最晚与最早之差。只比较同一步的主机时间。若差距大，先查落后 rank 的调度、抢占、CPU 亲和性及 NUMA。CPU 时间包含忙等，墙钟与 CPU 时间之差也可能包含等待设备，两者均不能单独判定 CPU 瓶颈。
- `engram_pending_fraction` 统计进入 T6 管理器时仍需准备 Engram 的比例。`engram_graph_inputs_fraction` 统计已有内置图输入缓冲的比例。二者均为 0 时可能已经在外部流提前查表。T6 管理器调用还可能包含图重放前的准备，不能将其全部算作图内计算。

## 复算已有记录

如果实际吞吐明显低于接受长度除以稳态 step，优先复算原始请求。设置 `EXISTING_RUN` 为已有 03A 双组结果目录（含 plan.json），`EXISTING_ROUND` 使用该轮原编号。相同方法适用于已完成的 04B。只运行 CPU 端导出，保留原始计时，不启动模型或 Docker。若当前只有首组完成，可加 `--profiles fast-qb-wo-overlap-ep`。

```bash
python3 -B deploy/ascend/feedback.py --run "${EXISTING_RUN:?既有结果目录}" \
  --brief --round "${EXISTING_ROUND:?原轮号}"
```

新简报按组、输入长度给出 `ttft_ms` 和 `edge_mean`。对同一长度的请求按位置取平均，单位 ms。启用八路 rank trace 的组保留原有精简格式，需在完整 audit 中查看首尾。

- `first3_ms` 和 `last3_ms` 是稳态计时去掉的前后三个 T6 间隔，按时间顺序排列。原有正式 mean 和 P95 不变。
- `before_first_pair_ms` 包括从第一条执行记录到首个连续 T6 区间开始的部分，可含 prefill。`after_last_pair_ms` 从最后一个连续 T6 区间末端算至最后一次执行入口。`unpaired_inside_ms` 为中间非连续区间。
- `token_minus_t6_ms` 是首末 token 时间差减去全部连续 T6 耗时，包括首尾六步在内。两个计时窗口端点不同，差值可为负。禁止把它直接当成主机空闲时间，或再与上述项相加。

## 04C 主机路径对照

若 04A 锁页拷贝异常，在卡空闲后先做本项。已有 04B 继续完成，不要打断或从头开始。用已验证的同一组逻辑设备，沿用 04A 的 `common`、`DEVICES` 和 `ROOT_OUT`，设置后续可用的整数轮号 `HOST_ROUND`。若切换了工作树，确认 `ROOT_OUT` 指向原来有 quick-1 和 quick-2 的目录。

```bash
: "${HOST_ROUND:?后续可用轮号}"
for i in 1 2; do
  env -u MODEL_DIR ./bench8.sh quick-check --host-path "${common[@]}" --devices "$DEVICES" \
    --output "$ROOT_OUT/host-$i" --timeout 600
done
python3 -B deploy/ascend/feedback.py --quick "$ROOT_OUT/host-1" "$ROOT_OUT/host-2" --round "$HOST_ROUND"
```

不需要模型、权重或组装镜像，会有一次 Triton 编译。记录各项 P50、P95、异常逻辑 rank，单位 µs。可用同一导出命令单独处理已有的 quick-1 和 quick-2。两类结果分开保留。

同时从已有引擎日志核对 Engram 存储类型、每 rank 的行数和容量、是否有注册失败或回退。可在原容器内只读核对 memlock 软硬限制和对应设备的 `/proc/svm/devN/feature/host_mem_pool`（能确认物理编号时）。只记录数值和逻辑 rank。缺文件标未知。不要修改驱动设置或重新申请整表。旧版曾让每个 rank 注册整个共享映射，当前 0.35 使用 TP8 分片。锁页拷贝成功、映射小表成功、全量注册成功和稳态查询速度是四个独立问题。

下一次正常构建后，`inspection.json` 中各 rank 的 `target.engram_buffers` 会在安装计时钩子时记录现有表的元数据。对两层分别核对 `codes` 和 `scales` 的后端、形状与字节数。`registered` 来自缓冲对象的注册标记，`device_table` 表示存在设备地址表，`pinned` 是 PyTorch 对 CPU 张量执行 `is_pinned()` 的结果。三项分别报告。缺字段或 null 表示未知。上述检查不读取权重、不改变分配策略，也不能证明每次查表的延时。只在下次自然启动时记录，旧镜像无需补测。

| 项目 | 对照含义 |
|---|---|
| h2d2m / submit2m | 同一次 2 MiB 锁页异步拷贝的设备事件跨度和 CPU 调用时间，二者会重叠 |
| graph2m | 静态地址连续拷贝 8 次，图重放时间除以 8，减少 Python 提交影响 |
| hbm_pair / uva_pair | 同一批变动索引，每步两层 Engram 读卡上表或注册主存表。均用 0.35 对应的实际查表解量化入口 |
| uva_hot_pair | 重复同一组索引的注册主存查表，对照地址局部性 |
| wall_copy | 独立重放小图并等到完成的参考值，图内只做 18 KiB 卡内拷贝 |
| wall_hbm / wall_uva | 单独重放两次查表组成的小图，从提交到完成的主机挂钟时间 |
| wall_stage | CPU 已有索引，在普通主存表查行并反量化，将两个 9 KiB 的 BF16 结果经锁页缓冲异步拷入卡上，再等到完成 |
| wall_roundtrip | 同上，计时内先从卡上取回 6 × 2 × 24 个 INT32 索引 |
| flow_hbm / flow_uva / flow_stage | 相同的变动索引，连续 16 对查表后等一次，主机挂钟时间除以 16。前两项各重放一次图，CPU 路径按事件交替复用两个锁页缓冲 |

保留 TP8 每卡 3 个头，6 个 token，24 列全局索引，宽度 256，INT8 码与每 32 个通道一份 FP32 缩放。图外切换索引，在预热和计时结束后与独立 CPU 参考逐值对照。每卡的映射主存表、普通主存表和卡上表各 216 MiB，锁页双缓冲合计 36 KiB。真实两层每步每卡有效读量约 10 KiB，另有地址、对齐及事务开销。实际大表的跨页访问和内存压力可能更大。

先比较 `hbm_pair` 与 `uva_pair` 的图内设备耗时，每次重放包含 16 对查表。再比较同一组 `wall_*` 或 `flow_*`。独立小图的调度、同步成本可能大于查表本身，不能用单次挂钟时间推算已入图路径的整步开销。CPU 对照仅重现按需解码和双缓冲传输，使用当前分片，未重现旧版索引规划、跨卡路由或线程绑定。所有对照都不含生成哈希的时间。旧版六项结果仍可单独汇总，已有结果无需补跑。新增对照标记为 `stage_version=1`。

- 只有普通拷贝或提交时间偏大时，检查 CPU 调度、负载和进程亲和性。连续拷贝的毫秒数不能直接当成 Engram 耗时。
- 仅主机查表稳定慢于卡上表，优先看主存、NUMA 和设备链路。若每对差距只有几十微秒，缩表上的查表差异无法解释几十毫秒的整步退化。若静态和变动索引差异大，后续再验证大表或真实路由。
- 卡上表也慢时，按设备和时间段检查限频、功耗、其他负载。若 04B 同样异常，先结合设备事件确认退化发生在 T6、T5 或图外。未取得阶段数据时，只补较慢一组的 dummy 诊断。

## 04C 锁页与 CPU 亲和性

若两次的慢 rank 不同，或 `graph2m` 也很慢，先完成已经启动的诊断，卡空闲后用以下方法检查。沿用同一批逻辑设备、同一 0.35 基础镜像，不加 profiler。合成表占每 rank 数百 MiB 主存。旧结果仍有效，新版使用 `stage_version=2`。汇总的 `pin_status[轮次][逻辑 rank]` 保留三项状态，未观测到的项为缺失或 null。

```bash
set -euo pipefail
umask 077
: "${ROOT_OUT:?本轮输出根目录}" "${DEVICES:?沿用 04A 的设备顺序}"
common=(--soc "${SOC:-a2}" --version 0.35 --offline --devices "$DEVICES" --timeout 600)
if [[ -n "${BASE:-}" ]]; then common+=(--base-image "$BASE"); fi
host_compare() {
  local trial=$1
  shift
  env -u MODEL_DIR ./bench8.sh quick-check --host-path --host-register "${common[@]}" \
    --output "$ROOT_OUT/place-$trial" "$@"
}
host_compare a1
```

先看 `place-a1/quick.json`，每个逻辑 rank 对照两层的 `uva_pair → registered_pair → uva_recheck`。前、后都用 0.35 默认分配的同一张表。中间使用先前 CPU 查表用的普通内存，在该项开始前做一次显式注册。四个范围总共 216 MiB/rank，沿用同一个 UVA 查表算子、索引序列和 BF16 对照。注册和释放均在计时外。记录 `probe-*.json` 的默认、普通和重注册表各自的 `pinned`、`registered`、`device_table`。注册失败则保留错误码，停在此项，不要通过驱动修改强行继续。

同时看 `graph2m → local2m → graph2m_end` 的 P50 和 P95。前后都用同一块锁页缓冲，居中为同尺寸卡内拷贝，三项均为 8 次图内拷贝均摊。卡内也慢时要检查设备等待。只有开头慢时先看时间漂移。每步 Engram 查表的数据量远小于 2 MiB。

若设备与 CPU 的亲和关系已从本机拓扑查清，按当前逻辑 rank 顺序设置 `HOST_NODES`，值为用逗号分隔的 8 个 CPU NUMA 节点号，可重复。确认可用 CPU 与节点有交集。无法确认时保留 A1 的分配对照即可，不猜近端。

```bash
: "${HOST_NODES:?按逻辑设备顺序核对的节点列表}"
host_compare b1 --host-nodes "$HOST_NODES"
host_compare b2 --host-nodes "$HOST_NODES"
host_compare a2
```

只约束当前测试进程在导入 PyTorch 前的 CPU 亲和性。未强制内存策略，保持系统、其他进程和模型不变。查看 `buffers` 时，`scope=exact` 表示覆盖整个内存映射，`containing` 是更大映射的页统计，不能单独归给一张表，`unknown` 表示不可判断。驱动分配的内存在部分机器上没有可见页统计。只在两组重复和时序都支持时才归因，分别导出 A 和 B 的汇总，保留各自的慢 rank 及是否变化。CPU 节点号与映射详情保留在本地。若仅无模型对照改善，等待引擎阶段证据后再决定是否改变引擎。

## 04F 固定图与锁页缓冲

复用 04E 核实过的两套 CPU 节点列表和原有设备次序。缺少拓扑依据、允许的 CPU 交集为空或设备在用时跳过。全程无模型、无编译，不变更系统配置，不动缓存。每个 rank 的两套小表和缓冲同时存活，单次约 140 MiB 主机数据外加运行时开销。与 04E 分开跑，参数中不用再加 `--host-register`。

```bash
set -euo pipefail
umask 077
: "${ROOT_OUT:?本轮输出根目录}" "${DEVICES:?逻辑设备列表}" "${HOST_NODES:?04C 原节点列表}" "${SWAP_NODES:?04E 对调列表}"
args=(--soc "${SOC:-a2}" --version 0.35 --offline --devices "$DEVICES" --timeout 600)
if [[ -n "${BASE:-}" ]]; then args+=(--base-image "$BASE"); fi
env -u MODEL_DIR ./bench8.sh quick-check --host-path --host-nodes "$HOST_NODES" \
  --host-cross "$SWAP_NODES" "${args[@]}" --output "$ROOT_OUT/cross-ab"
```

每个进程在 A 方案下初始化运行时，分别在 A 和 B CPU 上请求并写入缓冲。每项图只捕获一次。调用线程在 A、B、回到 A 三个阶段重放同一张图，运行时其他线程可能仍在 A。没有强制内存放置。保留未换 CPU 的 rank 作对照。若异常仍可复现，再反转初始化顺序做第二次。

```bash
env -u MODEL_DIR ./bench8.sh quick-check --host-path --host-nodes "$SWAP_NODES" \
  --host-cross "$HOST_NODES" "${args[@]}" --output "$ROOT_OUT/cross-ba"
```

- 每个 `quick.json` 需有 `stage_version=3`、27 项、各 32 个样本。比较慢 rank、交换对象和一个未交换 rank 的 P50、P95，单位 μs。按各自实际分配和重放顺序解释 AB 与 BA。使用 `feedback.py --quick` 时两次分别汇总。只保留逻辑 rank、时长和锁页状态，节点编号和页统计留在本地。
- 对 `dma2m`、`dma18k`、`uva` 和 `reg`，后缀首字母表示分配和写入时请求的 CPU 位置，尾部表示重放时调用线程位置。`_a_a → _a_b → _a_again` 固定源和图，`_a_a` 对 `_b_a` 固定调用线程位置。看变化是否随换绑和恢复而出现。只有包含映射信息时，不能从分配线程推断实际物理页归属。
- `dma2m` 和 `dma18k` 为每图 8 次锁页拷贝均摊，`local_a/b/again` 为同规模 2 MiB 设备内拷贝。`uva` 用 0.35 默认分配，`reg` 用普通 CPU 页显式注册，均每图 16 对 T6 两层查表均摊，逐值校验。18 KiB 是两层合计 BF16 行数对应的载荷，UVA 实际读取的是 int8 及其缩放。不能将大块拷贝时长直接当成每步查表时间。
- 核对 `pin_status` 中每 rank 的 18 块缓冲。两块拷贝源看 `pinned`，16 块表另看 `registered` 与 `device_table`。若任一图校验失败或注册失败，保留失败项及错误码，停止该组。微测不证明真权重驻留情况，也不能单独证明缓存压力是慢步根因。

## 04E 交换 CPU 节点

保持原设备次序、容器基础镜像和 `--host-register` 参数。复用 04C 的 `host_compare` 函数，只定义函数及配置，跳过已运行的命令。仅在按拓扑绑核能稳定复现慢 rank 时做此对照。找出一组稳定慢的 rank 和一组同样大小的正常 rank，交换这两组对应的 CPU 节点，其他 rank 不变。节点号只在本机使用。先核对 CPU 集合和剩余内存，不动系统缓存或驱动。

```bash
: "${HOST_NODES:?04C 原来的按拓扑节点列表}" "${SWAP_NODES:?交换两组后的节点列表}"
[[ "$SWAP_NODES" != "$HOST_NODES" ]]
host_compare swap --host-nodes "$SWAP_NODES"
host_compare back --host-nodes "$HOST_NODES"
```

逐 rank 比较 04C 后一次按拓扑绑核、本次交换和恢复。列出 `graph2m`、`local2m`、`graph2m_end`、`submit2m`、`uva_pair`、`registered_pair`、`uva_recheck` 的 P50 和 P95。检查锁页状态。慢 rank 随 CPU 节点移动才支持位置相关，仍需区分 CPU 提交、首次触页和驱动分配。若慢 rank 留在原处，优先看设备和链路。若恢复时异常消失，注明时间变化。不要据此直接改引擎绑定策略。完成后保留现场，后续只按新增任务执行。

## 04C 两次栈切换

只处理已保存的 T6/K5 八路 `kernel_details.csv`。在仓库根目录把 `CAPTURE` 指向一个已采集的组目录。脚本仅用 CPU 和 Python 标准库。两种长度分别运行。

```bash
for L in 128 2048; do
  python3 -B deploy/ascend/profile_gaps.py --edges "${CAPTURE:?组目录}/operators/$L"
done
```

看每个 rank 的 `before_reduce`。编号从 0 起，80 是主干最后一次 FFN 归约结束到草稿 embedding 归约开始，87 是草稿最后一次 FFN 归约结束到下一主干 embedding 归约开始。先检查 43 个注意力、43 次路由和 88 次归约顺序，再只取首尾各去三个 prepare 区间后完整落在中段的窗口。两个位置的样本数可能不同。

- 分长度、位置列出慢 rank 和对照 rank 的样本数、平均窗口 `window_ms`、平均未覆盖 `uncovered_ms`、未覆盖中位数及最大单段 `max_gap_ms`。对主要空段给出 `top_gaps` 中相邻任务名和 `ms_per_window`。该值是同一对名称之间空段之和除以全部窗口数，前五项不一定覆盖全部空段。
- 若空段集中，回查已有时间线对应位置的拷贝、事件等待、图下发和采样。只按单个设备的时钟取跨流并集。相邻名称用于定位，不能证明前一任务阻塞了下一任务。CSV 缺少的任务也可能占用设备。没有对应轨道时标为未知。保留原始文件在当地。
- 缺少完整窗口或顺序校验不通过时，记录原因并沿用下方普通分析。无需重新采集或重跑。

## 04C 本地 profiler 分析

先记录当前运行的权重类型、版本、组别和已完成内容，勿中断正在跑的任务。分开判断长输入开头的停顿和去首尾后的稳态退化。

1. 先看同一轮的 `plan.json`。只有 requests 时先做上面的 CPU 复算。若有 `diagnostics.json`，对比不带 profiler 的稳态、事件 cycle 和 T6、T5、两图之间、上一轮 T5 到下轮 T6 的时间。只在同一口径下比较。TTFT 不包含在首末 token 的时间差里。
2. 有 profiler 文件时，先读 `operators/<长度>/summary.json`、可用的 `ranks.json` 和 `.operators.md`，然后运行下面的 CPU 分析。旧的正常 trace 可单独作为参照。标明版本、布局和采集选项。原始 trace 和日志留在本地。
3. 用 trace viewer 查开头三个连续 T6 的附近，特别是第二个间隔。查看 prefill 尾部、第一二次图提交、同步和锁页拷贝、Engram UVA、HCCL。稳态另选一个普通步和一个长尾步。逐个区分设备在计算、卡间等候、没有可见 kernel 的空段。若未开启 CPU 采集，不推断 Python 在哪行等待。
4. 八路均有数据时，看同一个集合通信序号之前各 rank 的局部耗时、最长者分布、88 次归约的累计时间与分散程度。不要直接相减不同设备时钟。计算与通信可能重叠，HCCL 耗时含等待。不要把最慢卡差值重复加到通信耗时中。

```bash
# CAPTURE 指向某一组的目录，不是整个套件
for L in 128 2048; do
  python3 -B deploy/ascend/profile_gaps.py "${CAPTURE:?组目录}/operators/$L"
done
```

也可直接传单个 `kernel_details.csv`。脚本按 `prepare_dflash_inputs` 切分，保留首个标记之前、最初和最后各三个区间以及中段。与 execute_model 的边界不同，不能直接把第二段等同于第二个 T6。跨流取区间并集，`uncovered_ms` 是 CSV 未覆盖时间，`max_gap_ms` 是其中的最大连续空段。它们不等同于实际设备空闲。`hcom_ms` 与 `uva_ms` 只统计能识别的任务名，包含在可见区间内。若 UVA 计数为零，需核对算子名称和实现。

**补采条件**　仅当 04B 仍慢、尚无可比 trace 且 04C 单算子未能定位时，选一个能复现的组。两组都慢时先选原生，只有候选慢时改用候选。复用已有 04B 镜像。不因只缺一项历史数据重跑两组。以下为额外一次 dummy 初始化，正式计时后才执行独立短请求与 Level0 采集。若已有正在执行的同等诊断，直接复用。

```bash
: "${IMG:?已构建 04B 镜像}" "${MODEL_DIR:?配置目录}" "${DEVICES:?八个设备}" "${PROFILE_OUT:?新目录}"
PROFILE=${PROFILE:-native-ep}
grid=()
if [[ "$PROFILE" == fast-qb-wo-overlap-ep ]]; then grid=(--kernel-cores 20); fi
./bench8.sh run --offline --soc a2 --version 0.35 --image "$IMG" --devices "$DEVICES" \
  --model "$MODEL_DIR" --weights dummy --profiles "$PROFILE" "${grid[@]}" \
  --lengths 128,2048 --tokens 256 --repeat 2 --seed 77 --context 8192 --memory 0.90 \
  --temperature 1.0 --draft graph --sum-method native --hccl-mode inherit \
  --diagnose --operators --rank-trace --output "$PROFILE_OUT"
```

优先记录两行简表，每个长度一行。包括正式 mean / P95、事件 T6 / T5 / 图外、profiled cycle、最大空段、UVA 次数和耗时、归约耗时、最晚 rank 分布。附主要异常所在区间及证据，区分确定的观测和推测。仅在带 profiler 时出现的空段不计作可节省时延。如果未复现，保留已有证据，暂不补采真实权重。

## 已有容器的主机等待

若 dummy 也出现持续慢步，在已有诊断请求的稳态段读一次。仅适用于本次 bench8 独占、PID 命名空间隔离的容器。先核对当前组、镜像及容器 ID。不要在宿主机或共享进程空间运行。没有合适的窗口就跳过，勿为此重跑。记录有采样的时间段，排除在正式成绩外。

```bash
: "${CID:?本次 bench8 诊断容器}" "${PROFILE_OUT:?本次诊断输出目录}"
test -z "$(docker inspect -f '{{.HostConfig.PidMode}}' "$CID")" &&
  docker exec -i "$CID" python3 -B - --bench-container --seconds 10 \
    < deploy/ascend/host_wait.py > "$PROFILE_OUT/host-wait.jsonl"
```

每秒一行。看最长单线程可运行但未获调度的累计时间 `threads.wait_max_ms`，与 CPU 限流次数 `cpu_stat.nr_throttled`、CPU 压力和分页变化是否同时增加。线程合计可超过墙钟时间，不能归到某次推理或逻辑 rank。等待同步、阻塞 I/O 不计为运行队列等待。主机 `host_*` 为系统范围的背景值，`cgroup_*` 和限流计数以容器可见的 cgroup 根为准，可能包含其它工作。缺字段或内核未启用调度统计时不能排除主机瓶颈。只记录计数变化范围和所处阶段，不附容器标识。不单凭这些值判定慢步原因。

## 可选的专家投影与归约联合测试

当八卡时间线显示大量归约等待，或完整 dummy 初始化仍太慢时，用基础镜像和小型合成权重筛选。若 04C 已经解释了异常，先记录证据，无需追加本项。先跑继承配置和固定顺序 FP32 求和两个版本。检查数值通过后再看 P50 和 P95。需要消除顺序影响时以相反顺序复测。输出目录不能重复。

```bash
: "${CHAIN_OUT:?新目录}" "${DEVICES:?同一组八个设备}"
for mode in inherit aiv-gather; do
  env -u MODEL_DIR ./bench8.sh quick-check --soc a2 --version 0.35 --offline \
      --devices "$DEVICES" --ep-chain "$mode" --output "$CHAIN_OUT/$mode" --timeout 600
done
```

输出 `quick.json`，每个数是整条测试链的 µs。可对每一模式分别用 `feedback.py --quick` 导出。另有 `aiv-fp32` 用 FP32 AllReduce 交叉验证。仅更改当前探针进程的配置，未修改引擎默认值。

| 项目 | 内容 |
|---|---|
| reduce_link | 81 次 T6 与 7 次 T5 归约，加连接数据依赖的辅助指令 |
| route / even | 40+3 层 W1、W2 两次 CANN W4A8 GMM，分别按固定归属和模拟均衡归属分配，省略通信 |
| route_reduce / route_reduce2 | 在原归属下穿插 88 次归约，保留跨阶段读写依赖。两次采样夹住均衡组 |
| even_reduce / even_reduce2 | 将每层非空专家轮转分配给各 rank，保留各专家命中的行数。未计入重排或迁移专家的代价 |

使用仓库 `routes.npz` 的第一步 L128 合成请求，主干交替读两套各 48 个专家的权重，草稿复用一套 16 个专家。投影之间用非零判定和拷贝维持依赖。未实现注意力、门控、激活、共享专家、采样和调度，不能用结果换算整步或 tok/s。双设备模式只保留头两个 owner 的负载，不能外推八卡。优先比较相同归属、相同投影下的联合用时。独立归约与计算有重叠，不能把它们直接相加。合成数值检查不替代真权重精度验收。

## 后续按结果选择下一项

- 两组一起慢时，先按 04C 检查。若仅候选慢且有共享专家干扰的证据，再比较 `--profiles fast-qb-wo-core-ep,fast-qb-wo-overlap-ep`，只改变共享专家的并行方式。
- dummy 正常而真实权重慢，先比同机的 CPU、I/O、主机内存、换页、锁页、NUMA 和 Engram 路径。加载慢不能直接解释稳态慢。利用已有真实轨迹核对路由。只有真实路径可复现时，再做一次带诊断的真实候选。
- 单算子更快、整步持平或回退时保留原档。先看目标阶段有没有缩短，再看是否挤占并行分支。值得晋级的候选在两个输入长度均复测，交换启动顺序并恢复 512 token、3 次重复，检查 P95 和有效覆盖。

## 04D · 真权重一次加载兼做性能和精度

仅在定位需要真实权重或候选进入验收时做。沿用同镜像、同引擎参数。每个组独立加载一次，在所有性能请求与可选诊断完成后，用同一个引擎执行评测。已取得可比的基线时只跑候选。按原有评测脚本生成官方 8-shot chat 的 GSM8K-200 输入，固定题序。每行是只含 `prompt_token_ids` 的 JSON 对象，每题加 512 个输出 token 不能超过上下文。只读挂载本地文件。没有评测输入时省去 `--eval-prompts`，不要自动再加载一次模型。

```bash
: "${EVAL_IDS:?本地已分词的评测 JSONL}" "${REAL_ROUND:?真实权重新轮号}"
./bench8.sh run "${args[@]}" --weights real --tokens 512 --repeat 3 --diagnose \
  --eval-prompts "$EVAL_IDS" --output "$ROOT_OUT/real"
python3 -B deploy/ascend/feedback.py --run "$ROOT_OUT/real" --brief --round "$REAL_ROUND"
```

每组本地 `eval-output.jsonl` 含从 0 开始的 index 和 token_ids。温度为 0，允许 EOS。用原有评测脚本按相同 tokenizer 解码及 `####` 数值规则评分，核对题数、正确数和逐题翻转。只将汇总正确数通过 `--gsm8k 组名=正确数/200` 附给对应的真实权重结果。评测输入、输出及未脱敏日志留在本地。

## 04G 分配位置替换

先复用 04F 两个方向的原始结果。按逻辑 rank 列出 `uva` 和 `reg` 两类实际查表的 P50 与 P95，保留 `_a_a`、`_b_a`、`_a_b`、`_b_b`、`_a_again`、`_b_again`。同表列出 `dma18k`、`dma2m` 和 `local`，标记哪些查表随分配变化，哪些只与建图或初始化所在位置相关。核对各缓冲的 pinned、registered、device_table 以及页归属证据。只报 exact、containing、unknown 及是否符合预期，后两类不能证明物理落页。设备内拷贝不读主存源，若也慢，需保留初始化或共享资源因素。单凭 18 KiB 的传输不能解释完整引擎的长时间等待。

再跑一次替换。A 仍是原拓扑，B 仅将分配时出现异常的 rank 改到已验证健康且有余量的 CPU 节点，其余 rank 不变。这里不互换，目标是让八路同时避开异常分配。既有权限、空闲检查、镜像和设备顺序同 04F。无需模型，不改变系统缓存、驱动或全局内存策略。

```bash
set -euo pipefail
umask 077
: "${ROOT_OUT:?04 本轮目录}" "${DEVICES:?原设备顺序}" "${HOST_NODES:?原拓扑}" "${GOOD_NODES:?替换计划}"
: "${ROUND:?整数轮号}"
[[ "$HOST_NODES" != "$GOOD_NODES" ]]
common=(--soc a2 --version 0.35 --offline --devices "$DEVICES" --timeout 900)
if [[ -n "${BASE:-}" ]]; then common+=(--base-image "$BASE"); fi
env -u MODEL_DIR ./bench8.sh quick-check --host-path --host-nodes "$HOST_NODES" \
  --host-cross "$GOOD_NODES" "${common[@]}" --output "$ROOT_OUT/cross-good"
python3 -B deploy/ascend/feedback.py --quick "$ROOT_OUT/cross-good" --round "$ROUND"
```

对比全部八个 rank 的最大 P50、最大 P95 和对应逻辑 rank。若替换只改善拷贝，查表无变化，保留该负结果。若 `local` 或两类查表仍慢，交换上条命令的两个节点列表，另存为 `cross-good-first`，检验初始化位置影响。不要重跑权重。收到结果后再选引擎改动。

## 04H 分配范围与整步对照

先补 04G 中的反向初始化 `cross-good-first`，只运行缺少的那一次。初始化时用 `--host-nodes "$GOOD_NODES"`，替换缓冲时用 `--host-cross "$HOST_NODES"`。比较两个方向相同分配条件下的 `local`、`dma18k`、`uva`、`reg`，保留各项最慢逻辑 rank、P50、P95。若没有两种查表的完整对照，先补读已有 JSON。大块拷贝改善不能证明实际的两层查表、通信或整步已恢复。

新选项 `--engram-nodes` 只在原生 0.35 `_allocate_host_table` 构造码表与缩放表时临时改变调用线程的 CPU 亲和性。它使用该 worker 当前允许的 CPU 与目标节点的交集。原分配、对齐、注册、后续填充与回收逻辑不变。构造返回或抛错即恢复原亲和性。无内存强绑定，不强制物理页归属，不改变推理阶段的调度策略。默认关闭。参数按逻辑 rank 给八项，数字为经验证且有余量的目标 CPU 节点，`x` 表示该 rank 不动。只替换出现异常的分配，不将整机任务集中到一个节点。若没有合适交集、表注册未验证或没有使用该构造器，保留错误和已有数据，停止本组。

A2 使用 04G 的两套列表和同一设备顺序。原拓扑和替换列表必须各含八项。以下仅用 1214 的配置文件和 dummy，沿用 04B 的内存和空闲核验。设置新的整数轮号。不清缓存，不改驱动，不开启其他整模实验。

```bash
set -euo pipefail
umask 077
: "${HOST_NODES:?原拓扑}" "${GOOD_NODES:?替换分配}" "${DEVICES:?设备顺序}"
: "${MODEL_DIR:?1214 配置目录}" "${ROUND:?新整数轮号}"
NODES=$(python3 -B - "$HOST_NODES" "$GOOD_NODES" <<'PY'
import sys
sys.path.insert(0,'deploy/ascend')
from placement910 import node_plan,engram_plan
a,b=[node_plan(v,8) for v in sys.argv[1:]]
value=','.join('x' if i==j else str(j) for i,j in zip(a,b))
engram_plan(value)
print(value)
PY
)
ROOT_H="runs/04h-r$ROUND"
[[ ! -e "$ROOT_H" ]]
IMG_H="dsv41-8rank:a2-04h-$(git rev-parse --short HEAD)"
common=(--soc a2 --version 0.35 --offline --image "$IMG_H" --devices "$DEVICES")
if [[ -n "${BASE:-}" ]]; then common+=(--base-image "$BASE"); fi
env -u MODEL_DIR ./bench8.sh build "${common[@]}" --suite first-ep --build-jobs 8
h_run() {
  local tag=$1
  shift
  ./bench8.sh run "${common[@]}" --model "$MODEL_DIR" --weights dummy \
    --profiles fast-qb-wo-overlap-ep --kernel-cores 20 --hccl-mode inherit --sum-method native \
    --draft graph --seed 77 --temperature 1 --memory 0.90 --context 8192 \
    --lengths 128,2048 --tokens 256 --repeat 2 --diagnose \
    --output "$ROOT_H/$tag" "$@"
  python3 -B deploy/ascend/feedback.py --run "$ROOT_H/$tag" --round "$ROUND" --brief
}
h_run placed --engram-nodes "$NODES"
h_run default
```

第一组结束就记录结果。如果 `--diagnose` 仅因贪心重放分歧返回非零，在新的 shell 单独跑该次的简报命令，保留失败标记。确认两种长度计时均完整后继续缺失的对照。若存在其他错误不要忽略。只在两个结果有明显差异、怀疑机器状态漂移时，用同一函数 `h_run placed-again --engram-nodes "$NODES"` 补一个反向对照。每次都用新目录。

核对各 rank 的两对 code、scale 均 registered 且 device_table 存在。对比分配时调整的逻辑 rank 数、两种长度 mean、P95、主干图、草稿图、图外时间、worker 偏斜、HBM 与异常项。简报只留逻辑 rank，CPU 节点列表留在本地。若整步无改善，区分表大小、非 Engram 缓冲、HCCL 等待与初始化效应，不直接扩展到全进程绑核。结果不计作真实权重加速，等结果后再安排真权重。

## 04I 真权重验收

A2 先核对 04H 的 placed 组已完成计时，八个 rank 的码表、缩放表均已注册且存在设备地址表。沿用当时的设备顺序、镜像 ID 与已经验证的分配参数。若更换机器、拓扑或 CPU 集合，先核对分配条件。不得将同一个节点映射硬编码到其他设备。确认八个设备空闲，主机内存、共享内存及对应节点余量满足完整 1214 W4A8 权重和 Engram 卸载。与 A3 的 05 独立推进。

在仓库根目录设置 Bash 变量。用 04H 的镜像名或不可变 ID 设置 `IMG_H`，使用其 placed 组的八项参数 `NODES`。核验 `MODEL_DIR` 指向完整权重目录。优先准备既有 8-shot chat、固定题序、200 条已分词的 `EVAL_IDS`，格式见 04D。确无题集时可省略，记录未评测，不为此重新加载。选择新的整数轮号 `ROUND`。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?04H 八个设备原顺序}" "${IMG_H:?04H 现有镜像}" "${NODES:?04H placed 参数}"
: "${MODEL_DIR:?完整 1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
OUT="runs/ep8-04i-r$ROUND"
[[ ! -e "$OUT" ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
args=(--soc a2 --version 0.35 --offline --image "$IMG_H" --devices "$DEVICES"
      --weights real --suite first-ep --engram-nodes "$NODES"
      --kernel-cores 20 --hccl-mode inherit --sum-method native --draft graph
      --seed 77 --temperature 1 --memory 0.90 --context 8192
      --lengths 128,2048 --tokens 512 --repeat 3 --diagnose)
if [[ -n "${EVAL_IDS:-}" ]]; then
    [[ -f "$EVAL_IDS" && $(awk 'END{print NR}' "$EVAL_IDS") == 200 ]]
    args+=(--eval-prompts "$EVAL_IDS")
fi
env -u MODEL_DIR ./bench8.sh plan "${args[@]}"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --output "$OUT" || status=$?
printf '04I exit=%s\n' "$status"
if [[ -f "$OUT/native-ep/done.json" && -f "$OUT/fast-qb-wo-overlap-ep/done.json" ]]; then
    python3 -B deploy/ascend/feedback.py --run "$OUT" --brief --round "$ROUND"
fi
```

先跑 `fast-qb-wo-overlap-ep`，再跑 `native-ep`。两组采用相同的分配策略和原生归约。计时阶段保持无 profiler。诊断和评测使用每组已经加载的引擎。开启诊断时无需等待 `FIRST_EP` 标志。首组的 `done.json` 写完后，可在另一终端用相同的 `OUT` 和 `ROUND` 记录首组，保持原任务运行。

```bash
python3 -B deploy/ascend/feedback.py --run "$OUT" --profiles fast-qb-wo-overlap-ep \
  --brief --round "$ROUND" --dest runs/feedback/first
```

分别记录两个长度的样本数、mean、P50、P95、实际 decode、接受长度和 4.661 归一吞吐，附 T6、T5、图间耗时及慢 rank。核对目标网格、Wo 和 paged 覆盖、八路注册及峰值显存。用 04D 的方法在本地评分，补充各组正确数和逐题翻转数。保留非零退出、canary 和逐长度重放的真实状态。重放不稳定或输出不一致时仅作观察，不能宣称通过验收。若一组失败，记录首个失败阶段和已有结果，不自动重复加载。无需额外跑 03C。

此轮比较优化组与同策略的原生组。不能单独估算真实权重下更换分配节点的收益。仅在已复核的位置使用该选项，八路默认值仍保持原样。

## 04J 共享专家上下投影

04I 的两个进程组都已退出后，选一个可用的逻辑设备。按[共享专家上下投影](micro-910.md#共享专家上下投影)执行一次，设 `SOC=a2`。本次测试不修改八路默认算子。保留 CANN、自研原版、单独改上投影、单独改下投影、同时改两者的对照。优先看 910B3 在实际 20 Cube 下能否同时降低均值与 P95。记录完等待下一轮，不触发新一轮权重加载。

## 04K 归约前的负载差

用同一轮 02F 布局筛选已有的八路结果。将 `LAYOUT_RUN` 设为包含两个配置子目录的运行目录。命令仅在 CPU 上读取每种长度目录下的 `summary.json` 和 `ranks.json`，无需模型、驱动、镜像或新的 trace。若缺文件，记录缺少的配置和长度即可。若校验失败，保留失败原因，勿用其他轮的数据填补。

```bash
python3 -B deploy/ascend/rank_skew.py --run "${LAYOUT_RUN:?02F 已有运行目录}"
```

保留两种布局和两种长度的输出表。只需配置、长度、样本数和数字，不需要主机路径、原始 trace、请求内容或逐 token 路由。优先看主干的 40 个注意力和 40 个 FFN 边界。草稿各有 3 个。其余两处包含模型间切换。时间单位均为每步毫秒。

- `gap` 是各 rank 在上一归约完成到下一归约开始的本地间隔均值合计，含计算、其他通信和调度。`reduce` 是各 rank 归约耗时均值合计，含等待。二者之和为该组区间总耗时。单列的 rank 0 算子累计与这两个指标有重叠。
- `fixed` 是本组固定一个 rank 的最大平均间隔合计减去 gap。`fixed_rank` 是对应的逻辑编号。若多个组都由同一 rank 拉长，优先检查该路主存访问和调度。
- `position` 是按归约位置分别选平均最慢 rank 后再多出的时间。`step` 是进一步允许每个位置在每一步选择不同 rank 后多出的时间。若 EP 的主干 FFN 两项明显高于同轮 TP，优先查路由负载随层和步的变化。
- 三项相加等于该组原有 spread。各组独立选最大值，分组的 fixed 不一定能加成 all 的 fixed。上次归约的结束时刻也会影响下一段。不能把 spread 叠加到 reduce 上，也不能由两者相减断定纯传输成本。对比同时保留 TP 的补零、布局和内核差异。所有数字取自独立诊断请求，正式 step 另列。

## 04L 模型切换区间

沿用 04K 的 02F 目录，检查 04K 中 `other` 的两个归约前间隔。只读原有 JSON 和已有的 kernel_details.csv。无需 Docker 或 NPU。若缺 CSV，仍可从已有 JSON 计算两个间隔的均值。若没有结果目录则跳过。不要补跑模型或重新导出原始 trace。

```bash
python3 -B deploy/ascend/rank_edges.py --run "${LAYOUT_RUN:?02F 已有运行目录}"
```

保留命令的数字表，注明缺项。先看 EP 短输入，然后核对 TP 和长输入。无需原始轨迹或请求。对外只保留固定标签与数字。

- `cycle` 等于 04K 整步的 gap 加 reduce，按独立诊断窗口算。两个 `saved_gap` 之和等于 04K 的 other 行 gap，不含两次 embedding 归约本身。80 从主干最后一次 FFN 归约结束到草稿 embedding 归约开始，87 从草稿最后一次 FFN 归约结束到下次主干 embedding 归约开始。两段都可能跨越图内和图外。
- `full` 与 04K 同一批区间。各 rank 各段均值需要和保存的结果对上。另列 `interior`，只保留落在去掉首尾各三个 prepare 间隔后完整覆盖的窗口。每路次数列为 count_per_rank，window 为均值，p50 和 peak 在所有 rank 与所有入选窗口上计算。两段的 interior 可能有不同样本数。
- 单位为 ms。uncovered 是 CSV 全部流的任务并集未覆盖的时间。gather 仅统计标明 hcom_allGather 的区间，aiv 单列 AivKernel，uva 仅指 Engram 主存查表，mm 为算子名称包含 matmul 的任务，sample 为采样与拒绝相关任务。各列按截断后的并集计算，可能重叠，也未穷举所有算子。不要将这些列相加或将 uncovered 全部归因为主机空闲。缺 CSV 的配置注明 unavailable 即可。

## 04M 分次收集

只读 04L 使用的 02F 历史数据。若缺 CSV 或次序校验失败，记下配置、长度和原因即可，无需补采。若只有少量篇幅，优先保留 EP 短输入的 full 和 interior 全部行。保留数字即可，不需要路径或轨迹。

```bash
python3 -B deploy/ascend/gather_steps.py --run "${LAYOUT_RUN:?02F 已有运行目录}"
```

按本地时间顺序拆解从草稿最后一次 FFN 归约结束到下次主干 embedding 归约开始的区间。单位毫秒。先核对每个 rank 的总时长与 04K 记录一致，再对齐调用序号和之前可见的查表次数。不同设备的时间戳不直接相减。

- `uva` 代表该调用前已经出现的 Engram 主存查表次数。先看首次查表之前的调用，再比较两次查表之后的调用。AivKernel 单列，其名称无法证明通信类型。
- `gap` 为从前一调用结束到本次开始的平均时间，第一行从区间起点算起。hole 为这段中所有流均未覆盖的部分。call 为此次调用平均持续时间，p50 和 peak 是所有入选样本的中位数和峰值。end 是最后一段。各行 gap 与 call 的总和应与 04L 同口径的 window 一致。
- `min_call` 先按步取各 rank 的最短调用时长，再求均值。slow_gap、slow_hole 和 slow_call 每步都取本次调用前本地间隔最长的那个 rank，再分别求均值。若 slow_gap 大、slow_call 小，优先排查其调用前的额外工作和等待。若所有 rank 的调用都长，复查相同消息尺寸和调用顺序的通信。上一调用结束时刻也会影响结果。仅凭这些数字不能证明数据传输或 NUMA 是原因。

## 04N EP8 双流

只在 A2 用一个空闲逻辑设备，安排在已授权的八路诊断之后。使用本机 0.35 openEuler 基础镜像。测试 [EP8 共享分支双流](micro-910.md#ep8-共享分支双流)，无需真实权重或新的整模镜像。设 `DEVICE` 为获分配的设备编号，`ROUND` 为新的整数轮号。

```bash
set -eo pipefail
: "${DEVICE:?}" "${ROUND:?}"
OUT="runs/ep8-04n-r$ROUND"
env -u MODEL_DIR ./bench8.sh micro --soc a2 --version 0.35 --offline --devices "$DEVICE" \
  --micro-suite eppair --micro-owner busy --micro-length 128 --micro-layers 4 \
  --micro-samples 32 --build-jobs 6 --output "$OUT"
python3 -B deploy/ascend/feedback.py --micro "$OUT/micro.json" --round "$ROUND"
```

确认 `t6.calls` 和 `joins_per_capture` 均为 40，每组 `checked_per_path` 为 39,321,600。记录实际资源、网格、七组均值与 P95，特别是 `limited_vs_overlap`、`both_vs_overlap`、`resident_vs_overlap` 的配对胜数与区间。40 层中复用四套路由权重。不要把这个结果作为真实 40 套权重或整步结果。首轮到此结束。

## 图间元数据的单设备对照

当 T5 后、下次 T6 前的空段集中在多次 `_slot_pair` 和 `_plan_lookup` 之间时，先用已有轨迹检查这些操作的来源、实际计数、所在流和提交时刻。下面的独立实验只回答固定输入地址下，逐项提交、图回放与融合分别需要多久。不加载模型，不传输跨卡数据，不修改引擎。

在已有 0.35 openEuler 基础镜像的主机上使用一个已分配的空闲设备。每个命令启动一个临时容器，按 `TASK_QUEUE_ENABLE=1`、`0` 分别启动新进程。先看单次延迟，再看连续提交的均摊时间。可以用 `--queue 0` 或 `--queue 1` 反序复核。

```bash
set -eo pipefail
: "${DEVICE:?}"
for count in 1 8; do
  python3 -B deploy/ascend/slot_probe.py --soc a2 --device "$DEVICE" --samples 64 --batch "$count"
done
```

- 测试模拟单请求 T6，13 组槽位、5 组查表。压缩比例排列和输入为合成数据，预先准备视图，跳过 Python 元数据构造。用 8 种实际长度轮换输入，含奇偶、跨页、无效槽位和 8192 上限。输出逐元素对照 CPU，包括保护填充。融合核使用连续存储，仅用于实验。
- `split` 逐次提交 18 个核，`split_graph` 回放相同的 18 个核，`joined` 直接发射一个融合核，`joined_graph` 回放该核。每批打乱四组顺序。预热、输入重写与输出核验均在计时外。
- 每个进程打印一行 `SLOT_REPLAY`。记录每组均值、中位数、P95 和配对胜数。单位均为 µs/次。`submit_wall_us` 是提交墙钟耗时，`thread_cpu_us` 仅计当前 Python 提交线程的 CPU 时间，后台队列线程另计。`event_span_us` 是两个流事件间距，包含可能的断供。`through_sync_us` 为发起调用至结束事件后同步返回的墙钟耗时。这些量重叠，不求和。
- 当回放显著缩短间距而融合后增益很小时，优先查逐次主机提交与依赖。若两种回放仍明显不同，再查核数、设备调度和中间读写。主线程墙钟与 CPU 时间差只能提示等待，需结合运行队列、阻塞与其他线程来区分。该实验不复现 vLLM、真实八路的 CPU 竞争、Engram 或 HCCL，不由微测外推整步节省量。

两个 910C 单 DIE 的独立对照，设备 A 和 B 交换队列测试顺序。每组 64 批，进程内核验 173,824 个元素。下表为至同步返回的平均 µs/次，两个物理样本按 A / B 列出。表中图是临时独立创建的元数据小图。

| 队列 | 每批次数 | 逐项提交 | 回放 18 项 | 直接融合 | 回放融合核 |
|---|---:|---:|---:|---:|---:|
| 开 | 1 | 814 / 683 | 394 / 352 | 188 / 125 | 396 / 352 |
| 开 | 8 | 570 / 646 | 299 / 299 | 45 / 47 | 296 / 301 |
| 关 | 1 | 773 / 775 | 346 / 353 | 135 / 139 | 347 / 356 |
| 关 | 8 | 636 / 644 | 297 / 296 | 48 / 46 | 298 / 295 |

在该独立测试内，直接发射融合核最快。队列开启、单次提交时，18 项的提交线程 CPU 时间为 678 / 594 µs，墙钟为 683 / 599 µs。实际八路运行可能已将部分提交与在途工作重叠。把新工作并入已有主图的代价也需要另测。

## 04O 同引擎槽位合并

这轮检验准备 T6 时，合并多次槽位计算能否缩短整步。仍走原版注意力元数据构建，保留各缓存的输入、输出、页大小和 C2 条件。当前 1214 配置每个目标步有 13 次槽位计算，候选在原流上一次发射完成。T5、预填充和捕图保持原逻辑。开关默认关闭。

复用 04H 的 v0.35 openEuler 组装镜像和 placed 参数。先确认八个设备均空闲。使用完整模型目录的结构和元数据，dummy 模式不加载真实权重。运行脚本把准备测试所需的 Python 文件以只读方式挂入这次容器，记录源码摘要到 plan.json。未启用开关时没有这些挂载。

```bash
set -euo pipefail
: "${IMG_H:?04H 已建镜像}" "${DEVICES:?原八个设备}" "${NODES:?原放置参数}"
: "${MODEL_DIR:?1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
OUT="runs/ep8-04o-r$ROUND"
[[ ! -e "$OUT" ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
./bench8.sh run --soc a2 --version 0.35 --offline --image "$IMG_H" \
  --devices "$DEVICES" --model "$MODEL_DIR" --weights dummy \
  --profiles fast-qb-wo-overlap-ep --kernel-cores 20 --engram-nodes "$NODES" \
  --hccl-mode inherit --sum-method native --draft graph --seed 77 \
  --temperature 1 --memory 0.90 --context 8192 --lengths 128,2048 \
  --tokens 256 --repeat 2 --prepare-t6 slots --output "$OUT"
cat "$OUT/fast-qb-wo-overlap-ep/prepare.json"
```

一次启动保留常规对照。随后使用 128 输入和 64 输出的贪心请求，对每个满足条件的 T6 步先存原算子输出，覆盖缓冲区，再比较合并后的每个二维和一维槽位。八个 rank 均须覆盖，计时中拒绝回退或地址表重建。之后每种长度按同种子先关再开，换种子先开再关。全程不启用 profiler。计时结束恢复原实现。

读取该组的 `prepare.json` 和 `prepare.jsonl`。常规 `summary.json` 只含原配置。记录 checked_steps、greedy_match、两个长度各自的 off / slots 均值与 P95、norm4661、accept、decode_tps、same_output、same_counters 和 paired_ms_saved。正的差值表示候选更快。任一输出或计数不一致时单独标明，不能据此宣称等价。dummy 数据只筛性能。失败时保留该组 engine.log 首个异常与最后一条 PREPARE 记录。

## 04P 输入准备与分段计时

目标是减少两次模型图重放之间的主机工作，保留原有调度、拒绝采样、RoPE、Engram 权重位置和跨卡通信。仅对 0.35 V2、单请求单行、固定 T6K5、无预填充的完整图解码启用。每条请求第一个合格步仍由原版建立输入模板。后续步骤从设备读取拒绝采样后的实际计数。一个 Triton 核写本轮输入 ID、位置、序列长度、填充掩码、查询起点和最近三个历史 token。沿用原版 Engram 发布流程，只跳过已完成的历史读取。

`--prepare-t6 front` 在 04O 槽位合并基础上加入输入融合。输入校验把原版输出留作参考，再用候选重新写，比较动态字段、固定映射、图长度上界及原版 Engram 历史。计时期间每个请求每个 rank 须满足 warmed=1、front=history=eligible−1、audited=0。候选按请求清空模板，计时结束恢复原函数。

`--prepare-cpu` 在正式对照完成后额外执行两次连续的相同短输入贪心请求，再切到另一种模式重复。不重载权重，不启用 profiler。按每个 rank 的 T6 序号去掉开头和结尾各三步，查看 `prepare-cpu.jsonl`。四段依次为模型输入 inputs、块表和槽位源 tables、注意力元数据 metadata、Engram 输入发布 engram。每个 samples 项依次给出主机墙钟纳秒、线程 CPU 纳秒、轻微和重大缺页次数、主动和被动上下文切换次数。stats 给出时间均值（微秒）及其余计数总和。诊断覆盖所在线程的这些函数调用，无法涵盖其他线程和异步执行的设备任务。观察同一 rank 是否持续最慢、变慢是否伴随缺页或线程切换，不能从相关性直接推断原因。

`--prepare-t6 graph` 同样使用融合输入。它捕获原版目标模型的 `model_state.prepare_attn`，从同一个流重放独立的元数据图，涵盖 13 组槽位、5 份注意力计划和 C2 元数据。上游块表收集、采样和跨卡通信保持原逻辑。捕获仅在校验阶段进行，检查张量地址、布局和输出值。校验时覆盖全部可写槽位及计划再重放，压缩器保留的 PAD 向量只读。两种长度都用 64 输出逐步比对。短输入的贪心摘要与原 canary 比较，长输入用独立的原版请求比较。异步元数据构建、上下文并行或地址变化会停止测试。

### 04P 运行命令

使用原 04H 的四个环境变量和一个新轮号。本段供六个模式共用。04P 设 `export PREP_MODE=graph`，04Q 设 `export PREP_MODE=fused`，04R 设 `export PREP_MODE=joined`，04S 设 `export PREP_MODE=single`，04T 设 `export PREP_MODE=lookup`，04U 设 `export PREP_MODE=compare`。一次只启动所选实验，原版对照包含在同一进程内。

```bash
set -euo pipefail
: "${IMG_H:?04H 已建镜像}" "${DEVICES:?原八个设备}" "${NODES:?原放置参数}"
: "${MODEL_DIR:?1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
REPEATS=2
case "${PREP_MODE:?指定 graph、fused、joined、single、lookup 或 compare}" in
  graph) OUT="runs/ep8-04p-r$ROUND" ;;
  fused) OUT="runs/ep8-04q-r$ROUND" ;;
  joined) OUT="runs/ep8-04r-r$ROUND" ;;
  single) OUT="runs/ep8-04s-r$ROUND" ;;
  lookup) OUT="runs/ep8-04t-r$ROUND" ;;
  compare) OUT="runs/ep8-04u-r$ROUND"; REPEATS=4 ;;
  *) exit 2 ;;
esac
[[ ! -e "$OUT" ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
./bench8.sh run --soc a2 --version 0.35 --offline --image "$IMG_H" \
  --devices "$DEVICES" --model "$MODEL_DIR" --weights dummy \
  --profiles fast-qb-wo-overlap-ep --kernel-cores 20 --engram-nodes "$NODES" \
  --hccl-mode inherit --sum-method native --draft graph --seed 77 \
  --temperature 1 --memory 0.90 --context 8192 --lengths 128,2048 \
  --tokens 256 --repeat "$REPEATS" --prepare-t6 "$PREP_MODE" --prepare-cpu --output "$OUT"
D="$OUT/fast-qb-wo-overlap-ep"
python3 -B deploy/ascend/prepare_summary.py "$D"
python3 - "$D/prepare-cpu.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    rec = json.loads(line)
    print(rec['mode'], rec['repeat'], 'greedy', rec['greedy_match'])
    for phase in rec['ranks'][0]['stats']:
        rows = [(x['rank'], x['stats'][phase]) for x in rec['ranks']]
        rank, slow = max(rows, key=lambda x:x[1]['wall_us'])
        print(phase, 'wall_us', [round(s['wall_us']) for _,s in rows], 'slowest', rank, slow)
PY
```

读 `prepare.json` 和 `prepare.jsonl` 的 off 与所选模式配对，检查两个长度的 checked_steps、long_checked_steps、greedy_match、long_greedy_match 以及每个种子的 same_output 和 same_counters。逐步校验失败、未完整覆盖或计时中重建图会终止。贪心摘要和随机输出差异会保留，不能当作精度通过。主机调用可与前一张图的计算重叠，不能把主机缩短的时间直接算成整步收益。最终以无插桩的配对均值与 P95 为准。

### 保留 Triton 编译结果

`--weights dummy --prepare-t6 …` 默认复用 Docker 命名卷，直接挂载到镜像中 `env/base.sh` 设置的 `/opt/dsv41/cache/triton`。首次运行或出现新编译键时仍需编译。Docker 容器退出后，卷留在本机。相同镜像 ID 和 SoC 的后续运行复用同一个卷，切换 Python 探针时由 Triton 识别各自的编译键。请只在可信环境中复用卷，勿导入外部编译产物。此选项不缓存模型、输入数据或已捕获的执行图，不更改 vLLM 编译配置。

- `plan.json` 的 `triton_cache` 标明开关。实际执行时查看 `triton_volume` 和各组 `command.txt`，仅模型容器挂载该卷。
- 在带 `--prepare-t6` 的 `engine.log` 中查 `TRITON_CACHE` 的 start、warmup、end。记录文件数、引擎加载用时和首次预热用时。文件数只表示可见的 npubin 数量，同名文件重新编译也可能保持原数量。请把启动耗时和稳态 step 分开报告。
- 单独的 dummy 性能测试也可显式指定 `--triton-cache`。真实权重只在指定 `--prepare-t6` 和 `--triton-cache` 时复用同一镜像的缓存。双组同步测试和独立算子测试不使用该卷。要保留原有临时缓存行为，在命令上加 `--no-triton-cache`。已有运行不受影响，无需为此重跑。

## 04X 普通请求与对照请求的先后顺序

`engine.py` 在进入 `prepare_pair.run` 前已完成 canary 和普通请求。对照阶段还会插入校验及长输入参考请求。04W 的第一条仅为对照阶段的第一条计时记录。按实际记录复算两份已有结果，勿重建镜像或运行设备。

```bash
for run in runs/ep8-04v-r36 runs/ep8-04u-r35; do
    python3 -B deploy/ascend/prepare_history.py "$run/fast-qb-wo-overlap-ep" || echo "请核对缺项"
done
```

为兼容普通记录不完整的情况，先打印 `compare`，再打印 `ordinary`。**真实运行顺序是 ordinary 在前，compare 在后**。各自的 index 为独立文件内的行号。check 行只列配置。与两份日志都无关的预热、校验及参考请求不编号。按实际顺序给出两阶段的输入长度、种子、模式、输出数、均值、P50、P95 和超过 25 ms 的占比。脚本使用每条记录全部稳态步，允许不同轮数，不修改 04W 严格验收条件。若 04U 缺普通记录，仍能核对 compare 的实际配置。

`compare_minus_ordinary_ms` 只比较唯一匹配的 off 请求，正值表示后一次更慢。输出和实际接受序列仍可能不同。不要单凭这个差值确定冷启动、CPU 或通信的影响。只需汇总统计，不附原始日志或模型输出。

## 04W 按请求复核短输入慢步

仅需标准库和已完成的 `prepare.json`、`prepare.jsonl`。在仓库根目录运行，若保存位置不同，按实际目录调整。

```bash
for run in runs/ep8-04v-r36 runs/ep8-04u-r35; do
    python3 -B deploy/ascend/prepare_tail.py "$run/fast-qb-wo-overlap-ep" || echo "请核对该组输入"
done
```

- `chronological` 保留请求顺序。每一行统计 rank 0 的稳态间隔。查看相同模式下，均值和 P50 是否随请求序号一起下降。对比同一请求最初和最后四分之一的均值。短请求一律先运行，输入长度与实验顺序存在混杂。
- `slow/n` 为超过 25 ms 的比例，`longest` 统计同一请求内连续超过该阈值的最长步数。`excess_ms` 是所有步超过阈值的部分之和除以总步数。25 ms 只用于诊断，正式均值保留每步。`rank_mean_range` 仅为各 rank 的请求均值极差，不能定位某一步的最慢 rank。
- `lengths` 给出分组、配对差值、输出及接受计数是否一致。`forward_mean` 汇总 77、79，`reverse_mean` 汇总 78、80。顺序与种子绑定，结果不能单独证明因果。04U 为 dummy、256 输出，04V 为真权重、512 输出。跨轮差值不当作权重或调度的净影响。
- 本轮无需任何设备实验。只记录统计摘要，勿提供原始文本、张量、机器信息或原始日志。

## 04V 真权重同进程验收

用现有 openEuler 0.35 镜像和 04U 的设备顺序、Engram 分配、通信设置。先检查 04I 的完整 1214 权重目录、主机内存与设备余量。准备同一组 200 条分词后的 8-shot chat 提示，沿用 04I 的题序与本地评分器。下面只启动一个模型进程组。旧的普通请求单独保留，正式对照读取 `prepare.json`。计时、评测均关闭 profiler。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?04U 八个设备原顺序}" "${IMG_H:?04H 现有镜像}" "${NODES:?04U 放置参数}"
: "${MODEL_DIR:?完整 1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
OUT="runs/ep8-04v-r$ROUND"
[[ ! -e "$OUT" ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
args=(--soc a2 --version 0.35 --offline --image "$IMG_H" --devices "$DEVICES"
      --weights real --profiles fast-qb-wo-overlap-ep --kernel-cores 20
      --engram-nodes "$NODES" --hccl-mode inherit --sum-method native --draft graph
      --seed 77 --temperature 1 --memory 0.90 --context 8192 --lengths 128,2048
      --tokens 512 --repeat 4 --prepare-t6 compare --triton-cache --timeout 7200)
if [[ -n "${EVAL_IDS:-}" ]]; then
    [[ -f "$EVAL_IDS" && $(awk 'END{print NR}' "$EVAL_IDS") == 200 ]]
    args+=(--eval-prompts "$EVAL_IDS" --eval-prepare-t6 single)
fi
env -u MODEL_DIR ./bench8.sh plan "${args[@]}"
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --output "$OUT"
D="$OUT/fast-qb-wo-overlap-ep"
python3 -B deploy/ascend/prepare_summary.py "$D"
```

- 核对 warmup、end 的缓存记录、权重指纹、八个 rank 的 Engram 注册状态。沿用 04U 的逐步校验及反序配对规则。按输入长度记录各组 mean、P50、P95、4661 除以平均毫秒数、decode tok/s、接受长度、同种子差值、输出和计数是否一致。每组每个长度必须有四个种子。off 是关闭准备优化的同一 overlap 引擎，与官方镜像原生基线分列。
- `--eval-prepare-t6 single` 在同一进程内追加一次评测，候选使用已审计的 single。计时以外按相同题序对 `eval-output.jsonl`（off）和 `eval-single-output.jsonl`（single）分别评分，检查各 200 行、题号、翻转和缺失数。核验 `eval-prepare.jsonl` 有 400 行，候选每题核对八个 rank 的覆盖，单列 front 为 0 的过短题。若没有题集，可以只完成性能部分，注明精度未测。提示和生成内容均留在本机。
- 如已有同一版本、同一参数的完整结果，直接复算。任何一组检查不符都保留实测值及差异，不发布数值等价加速比。

## 04U 在同一个引擎比较两种输入准备方法

前几次启动之间，原版的提交耗时和最慢 rank 都可能变化。用 `--prepare-t6 compare` 固定同一组进程、权重、主干图和草稿图。先分别用原版核验 04S（single）和 04Q（fused）的短、长请求，再对每个长度按种子 77、78、79、80 轮流执行。奇数种子的顺序为 off → fused → single，偶数种子反向。两种候选使用相同的元数据缓冲区。fused 将输入、页表和元数据分开提交，single 合在一次发射。两者均保留原有 Engram 查表和跨卡通信。整个验证只启动一次，不改引擎默认路径。

- 用上方命令末尾的 `prepare_summary.py` 打印结果。先核验 `prepare.json` 顶层的 single 和 `fused_audit` 的 fused。两者分别要有短长两组八个 rank 的有效校验计数和贪心比对结果。
- `lengths` 下每个长度有三组统计。顶层差值为 off 减 single，`fused_vs_off` 为 off 减 fused，**重点看 `vs_fused.paired_ms_saved`**，每个元素是同种子 fused 减 single 的平均毫秒数。正值表示 single 更快。分别报告两长度、四个差值、P95 和两种顺序的方向。若候选只在一种顺序获益，保留观察结果。
- 查看三种配对的 `same_output`、`same_counters`，及各组接受长度。任一项不一致需保留记录，不能据此宣称等价加速。原版明显变慢时仍保留每一对样本，勿用跨进程绝对值排序。主机计时只在正式请求结束后运行，不能直接折算为整步节省。

## 04Q 直接合并元数据

`--prepare-t6 fused` 与 graph 使用相同的融合输入和原版对照。区别是把元数据图改成一次 Triton 发射。首次校验从原版取得实际页映射、计划表、旋转位置编码缓存和 C2 压缩器的输入输出。只缓存当前进程内的地址和布局。每步从设备读取真实长度、块号和位置，拒绝采样后无需 CPU 猜测推进步幅。

| Vector 分块编号 | 本轮工作 |
|---|---|
| 0–12 | 13 组二维和一维槽位。第 0 块另写长度、压缩长度和余数 |
| 13–17 | 3 份 SMLA、2 份索引计划，每份 1024 个 int32 |
| 18–29 | 两组 RoPE，每组六行，读取对应位置的 cos 和 sin |
| 30–35 | C2 压缩器状态、有效掩码、源位置和源 RoPE |

以上是程序分块，实际运行由设备调度。所有分块读取同一份输入长度，没有跨块的读后写等待。不替换 T5、预填充、注意力主计算、权重访问或 HCCL。仅用于相同的 1214 BS1 结构，布局不符时测试中止。运行时先设 `export PREP_MODE=fused`，再执行[上方共用命令](#04p-运行命令)。在该组 prepare.json 中比较 off 与 fused，比较不同实验时先看各自同一引擎的配对差值。

### 单 DIE 兼容性对照

使用 910C 单 DIE、逻辑 EP8 裁剪、dummy、v0.35、20 Cube 网格和本地开发算子，BS1 T6K5，输出 256，种子 77 和 78，顺序 AB、BA。两种配置分别在两台机器上独立对照。每个均值合并 78 个间隔。原版列为同一运行关闭 prepare 开关的结果。单位均为 ms。两次短输入诊断得到的 metadata 仅计主机调用，不计入正式 step 样本。

| 模式 | 配置 | L128 原版 → 候选 | L2048 原版 → 候选 | L128 / L2048 候选 P95 | 候选按 4.661 折算 tok/s | metadata 主机均值变化 |
|---|---|---|---|---|---|---|
| graph 初测 | overlap-ep | 9.375 → 9.499 | 10.505 → 10.694 | 10.795 / 11.884 | 491 / 436 | 3.436 → 0.075 |
| graph 初测 | tail-ep | 9.290 → 9.412 | 10.404 → 10.650 | 10.611 / 11.840 | 495 / 438 | 3.420 → 0.075 |
| graph 复测 | overlap-ep | 9.321 → 9.483 | 10.514 → 10.705 | 10.700 / 11.852 | 492 / 435 | 3.444 → 0.078 |
| graph 复测 | tail-ep | 9.128 → 9.410 | 10.379 → 10.618 | 10.634 / 11.812 | 495 / 439 | 3.226 → 0.077 |
| fused | overlap-ep | 9.279 → 9.187 | 10.493 → 10.390 | 10.472 / 11.974 | 507 / 449 | 3.365 → 0.094 |
| fused | tail-ep | 9.178 → 9.148 | 10.424 → 10.366 | 10.350 / 11.550 | 509 / 450 | 3.363 → 0.098 |

初测比较 40 个元数据视图，复测和直接合并额外检查 4 个 RoPE 视图。在两种配置上，两个模式的两种长度都通过各 63 步的贪心校验，同种子输出与接受计数也一致。直接合并的 8 次配对均值均下降，4 组 P95 有 3 组上升。最差的一组 P95 从 11.629 升至 11.974 ms。两种模式都显著缩短了元数据的主机调用，独立图在这批单 DIE 测试里增加了整步时间。结果仅用于筛选下一步候选。不能由此推算八路加速或真实权重精度。

## 04R 输入和元数据联合回放

在 04Q 的基础上，把下面四项放入同一个本地 NPU 图，每个完整 T6 步只提交一次这段工作。

1. 根据设备上的真实进度更新采样和草稿 token、位置、长度、填充以及 Engram 的 3 个历史 token。
2. 使用 vLLM 的块表收集逻辑，保留滑动窗口中已释放页的屏蔽。
3. 使用原始槽位计算逻辑，包括填充区和禁用写入的组。
4. 调用 04Q 的融合核，写入目标图使用的 DSA 元数据。

每个请求的首个 T6 用原生输入初始化模板。仅支持单请求、行号 0、T6K5、13 个缓存组。请求自己的行号映射仍供后续模块使用。图外保留主机状态更新、Engram 查表及跨卡收集、拒绝采样、T5 和预填充。该开关只影响同引擎配对测试。

首次审计遍历块数量缓冲池。每个槽位先等原读取完成，再用相同块数量重新提交，在该地址上捕获图并核对输出。审计结束必须回到原槽位。计时阶段按实时地址选图，任何未审计的地址、重建或漏跑都终止该组测试。不要移除失败检查。按 `PREPARE_CHECK`、`PREPARE_CHECK_LONG`、`T6_JOINED_CAPTURE` 和 `prepare.jsonl` 中的逐 rank 记录排查。每请求有 N 个合格步时，replays 应为 N−1。审计阶段 table_checks 为 N−1，计时阶段 table_checks 和 captures 都为 0。

设 `export PREP_MODE=joined`，再执行[共用命令](#04p-运行命令)。复用原镜像，Python 源码只读挂载。无需重新构建、加载真实权重或启动 profiler。先比较各自引擎内 off 和候选的均值、P95、逐对差值及接受长度，再跨实验比较。

### 已有八路结果的 CPU 汇总

仅需要保存过 `prepare.json` 和 `prepare-cpu.jsonl` 的组目录。04P 至 04U 可共用。缺少后一个文件时只汇总正式性能。

```bash
python3 -B deploy/ascend/prepare_summary.py "$D"
```

联合回放的主机提交计入 inputs，不能只比较 metadata。汇总按同一步、同一个 rank 相加 inputs、tables、metadata，再取八个 rank 中最大的耗时。输出其均值、P95、与同一步中位数的差距及最慢 rank 分布。它衡量主机调用耗时，各 rank 进入该步的时间可能不同。它不能直接度量集合通信的到达时间差，不能与设备等待相加。新版还单列 lookup，表示 forward 前实际触发的 Engram 查询和集合通信的主机提交耗时。较早的 engram 字段只覆盖历史 token 与请求参数的准备。

### 联合回放的单 DIE 验证

910C 单 DIE 裁剪 dummy、逻辑 EP8、20 Cube 网格，沿用上面的 v0.35 兼容性配置。每行来自同一个引擎内两对请求，两个方向各一次，每个模式 78 个稳态区间。[逐请求区间与覆盖记录](../results/prepare-joined.jsonl)保留了计时样本及配对检查结果。

| 配置 | 输入 | 整步均值 off → joined，ms | P95 off → joined，ms | joined 按 4.661 折算，tok/s |
|---|---:|---:|---:|---:|
| overlap-ep | 128 | 9.310 → 9.549 | 10.402 → 10.805 | 488.1 |
| overlap-ep | 2048 | 10.640 → 10.752 | 11.795 → 11.919 | 433.5 |
| tail-ep | 128 | 9.519 → 9.405 | 9.694 → 10.648 | 495.6 |
| tail-ep | 2048 | 10.427 → 10.601 | 11.588 → 11.785 | 439.7 |

两种配置在每个长度都通过了 63 步贪心检查，其中 1 步建模板、62 步核验联合回放。两个块数量缓冲区都在计时前完成捕获。8 对随机请求的输出摘要与接受计数一致。独立短输入诊断中，三段主机调用合计均值分别为 4.278 → 0.213 ms 和 4.426 → 0.215 ms。8 对中仅 1 对整步均值下降，四组 P95 均升高。保留为八路定位实验，默认关闭。

## 04S 一次发射完成输入准备

`export PREP_MODE=single` 后执行[共用命令](#04p-运行命令)。在 04Q 的 36 个程序分块上加入块表和槽位计算，另加 1 个分块处理输入与历史 token。37 个分块都从本步的设备进度和原始页表读取所需数据。每次传递当前的块数量缓冲区，跳过独立输入图的捕获和回放。主干图、草稿图、Engram 查表与集合通信不变。

限定 1214 的 BS1、T6K5、13 个缓存组、8192 上下文和 2048 槽位。首次 T6 沿用原生输入模板，后续每个完整 T6 只有一次 `_one`。校验阶段比较输入、历史、13 份块表、完整填充区和 44 个元数据视图。确认 T6_SINGLE 日志、每 rank 的 single 与 table_checks 计数。每请求 N 个合格步，single 为 N−1，captures 始终为 0。仅校验时 table_checks 为 N−1。与 04R 一样，用同一个 rank 的 inputs、tables、metadata 之和分析主机开销。

### 可选的成对轨迹

仅当原镜像已包含 operators 且需要采集时，在共用命令的 `--prepare-cpu` 后追加 `--operators --rank-trace --prepare-trace`。若只采 rank 0，省略 `--rank-trace`。同一次加载，在正式计时和 CPU 诊断后，每种长度按 off、候选各采独立的 96 token 请求。请预留两组轨迹空间。单独使用 `--operators` 只采恢复后的原版。

- 原版目录为 `$D/operators/<长度>/`，候选为 `$D/prepare-trace/operators/<长度>/`。
- 两边各有 capture.json、summary.json，八路采集还会有 ranks.json。CPU 汇总脚本同时读取两组轨迹，打印每步的核调用次数和累计设备时间，八路额外打印第 80、87 处归约前的逐 rank 时长及归约耗时。第 87 处的 gap 覆盖前一处归约结束到本次归约开始之间的工作，包含其他计算和通信。核对 prepare_mode、prepare_coverage，再对齐同一集合通信前的发射间隔与最晚到达的 rank。不要把不同长度、不同进程或不同步号的空段直接相减。
- 只用 prepare.json 的无 profiler 区间评价加速。采集失败时保留原始结果与首个错误。

### 单 DIE 复测

910C 单 DIE、逻辑 EP8 裁剪 dummy、v0.35、20 Cube 网格。本次用 512 输出、种子 77–80、ABBA 两轮。两种配置在不同机器，各自同引擎配对。每个模式 L128 包含 338 个稳态区间，L2048 包含 332 个。[逐请求计时及覆盖](../results/prepare-single.jsonl)可用于复算。

| 配置 | 输入 | 整步均值 off → single，ms | P95 off → single，ms | single 按 4.661 折算，tok/s |
|---|---:|---:|---:|---:|
| overlap-ep | 128 | 13.518 → 9.805 | 20.867 → 12.417 | 475.4 |
| overlap-ep | 2048 | 12.215 → 10.565 | 16.128 → 11.957 | 441.2 |
| tail-ep | 128 | 9.387 → 9.193 | 10.352 → 10.404 | 507.0 |
| tail-ep | 2048 | 10.413 → 10.337 | 11.561 → 11.494 | 450.9 |

16 对均值下降，输出摘要与接受计数一致，短长接受长度为 5.677 和 5.756。overlap-ep 的 off 明显偏慢，不能把这一组差值用于预测正常机器。tail-ep 的短输入 P95 略升。短输入独立 CPU 诊断中，三段主机调用分别从 5.262 降至 0.391 ms、从 4.221 降至 0.253 ms。

另用 tail-ep、L128 采单 DIE 成对轨迹。两侧各 17 个完整设备窗口，每步记录从 1074 条降至 1042 条。其中 slot_pair 从 14 次降至 1 次，plan_lookup 从 6 次降至 1 次，原生块表与槽位计算从各 1 次降至 0 次。候选每步 1 次新核，平均 13.04 微秒。该轨迹用于验证实际执行路径。尚缺八路同口径实测和真实权重精度结论。


## 04T 合并两层 Engram 查表

`export PREP_MODE=lookup` 后执行[共用命令](#04p-运行命令)。只需一个已有的 04H 镜像和一次 dummy 引擎启动。对两种长度分别按相同种子做三组对照，奇偶轮顺序相反。普通 `requests.jsonl` 仍是原版，三组对照单独保存在 `prepare.jsonl` 与 `prepare.json`。

| 组别 | 输入准备 | Engram |
|---|---|---|
| off | 原版 | 原版 |
| single | 04S 单核 | 原版 |
| lookup | 04S 单核 | 36 行一起查两层，一次 TP8 AllGather，再按头重排到两个常驻缓冲 |

每个完整请求首次 T6 仍用原版建立模板。后续每步的每个 rank 处理 2 层 × 6 个 token × 3 个本地头，每行 256 个 BF16 值。一次收集发出 18 KiB，原先两次各 9 KiB。总数据量不变。原有隐藏状态的 88 次规约也不变。仅支持同步的 TP8、DP1、无槽缓存的主机表。保留登记过的主机内存和原始表指针，沿用模型流，避免引入额外的跨流等待。T5、预填充和其他批量走原逻辑。

- 先看两个长度的 `checked_steps`、`long_checked_steps`、贪心配对、每个种子的输出和计数。每次审计在所有 rank 比对本地头的索引、掩码及收集后两层全部 BF16 位。每个请求有 N 个完整 T6 时，lookup 组应有 N−1 次 `lookups`，其中 `lookup_checks` 只在审计时为 N−1。single 对照两项均为 0。捕获期、表布局或输出不符即停，保留首个错误。
- 用 `python3 -B deploy/ascend/prepare_summary.py "$D"` 查看均值、P95、接受长度、逐种子差值和主机用时。以 `vs_single.paired_ms_saved` 的正值判断合并查表本身是否缩短整步。顶层 `paired_ms_saved` 同时包含输入准备的影响。若主机缩短但整步持平，继续保留 single。两次独立 CPU 诊断和可选轨迹不参与性能均值。
- 单设备无需模型也可以检查各 rank 的查表分区和收集后的排列。在同一 v0.35 环境中选用一个空闲的可见设备，运行 `PYTHONPATH="$PWD/runner:${PYTHONPATH:-}" python3 -B probes/engine8/prepare_lookup_test.py`。该检查使用合成表，覆盖不同大小的分块、跨页和历史 token。它不测试主机带宽或多机通信。

### 910C 裁剪引擎对照

下表用 20 Cube 网格、逻辑 EP8、BS=1、DSpark K=5，真实拒绝采样，512 输出，种子 77 至 80。每个物理配置各用一个引擎，按 4 对请求的全部稳态区间计算。三个模式的两个长度贪心、逐种子输出与计数均相同。[可复算的逐请求区间与覆盖计数](../results/prepare-lookup.jsonl)区分单 DIE 和双 DIE。双 DIE 只在两个实际进程间收集，按逻辑八路重复分片。此处没有物理八路及真实权重的结论。

| 物理 DIE | 输入 | off 均值 / P95，ms | single 均值 / P95，ms | lookup 均值 / P95，ms | lookup 按 4.661 折算，tok/s |
|---|---:|---:|---:|---:|---:|
| 1 | 128 | 9.862 / 11.103 | 9.749 / 10.923 | 9.772 / 10.930 | 477.0 |
| 1 | 2048 | 10.935 / 12.078 | 10.819 / 11.941 | 10.841 / 11.983 | 429.9 |
| 2 | 128 | 11.259 / 12.726 | 11.101 / 12.309 | 11.102 / 12.330 | 419.8 |
| 2 | 2048 | 12.369 / 13.412 | 12.247 / 13.278 | 12.261 / 13.306 | 380.1 |

独立的短输入诊断中，逐步取最慢 rank 的 lookup 主机耗时后求平均，单 DIE 从 719 降到 168 μs，双 DIE 从 1190 降到 405 μs。整步相对 single 持平或稍慢。该候选只用于排查八路主机提交和到达偏差，默认仍关闭。

## 04Y 和 04Z 单形状编译对照

仅测 910B3 八路 dummy。复用 04H 的镜像、CPU 放置、设备顺序和同一 Triton 缓存卷。两个独立进程按顺序各跑一次，禁止全模型静态编译、删除缓存、重建镜像、加载真实权重和自动重试。每个容器上限 600 秒。先执行 04Y，摘要核验通过再执行 04Z。任一失败即停，保留首个错误。

```bash
set -euo pipefail
: "${IMG_H:?04H 镜像}" "${DEVICES:?八个设备}" "${NODES:?原放置参数}"
: "${MODEL_DIR:?1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
for MODE in observe static; do
  case "$MODE" in
    observe) OUT="runs/ep8-04y-r$ROUND" ;;
    static)  OUT="runs/ep8-04z-r$ROUND" ;;
  esac
  [[ ! -e "$OUT" ]]
  ./bench8.sh run --soc a2 --version 0.35 --offline --image "$IMG_H" \
    --devices "$DEVICES" --model "$MODEL_DIR" --weights dummy \
    --profiles fast-qb-wo-overlap-ep --kernel-cores 20 --engram-nodes "$NODES" \
    --hccl-mode inherit --sum-method native --draft graph --seed 77 \
    --temperature 1 --memory 0.90 --context 8192 --lengths 128,2048 \
    --tokens 256 --repeat 2 --prepare-t6 compare --triton-cache \
    --compile-probe "$MODE" --timeout 600 --output "$OUT"
  D="$OUT/fast-qb-wo-overlap-ep"
  if grep -Eq 'Failed to execute dump json|NPUGraph: ERROR' "$D/engine.log"; then
    echo 'capture or dump error' >&2
    exit 1
  fi
  python3 -B deploy/ascend/compile_summary.py "$D" "$MODE"
  python3 -B deploy/ascend/prepare_summary.py "$D"
done
```

- **04Y** 保持原图执行。八个 worker 在模型预热之前接入 Triton 编译回调。记录编译器缓存命中与未命中，未进入编译器的内存复用不会触发回调。单独列出 canary 所含预热、四个普通请求和后续交叉对照的汇总。可以从日志中的 `LX_COMPILE` 按 rank 与 seq 核对。
- **04Z** 只允许 T6 的 `DynamicQuant`，BF16 ND 输入形状 `[6,5120]`。用独立样本收集，沿用 torch-npu 的进程隔离、跨 rank 合并、安装和重选流程。只允许 rank 0 发起一次 `op_compiler -j 1`，60 秒超时终止该编译进程组。多余 JSON、错形状、未重选、量化结果或 scale 不等都不能作为有效样本。要求八路均有 `reselected` 和 `sample_equal`。这能验证包重选和测试向量，实际模型逐次命中仍需独立证据。
- 记录编译耗时、加载耗时、每个普通请求的均值、P95、最大值、接受长度、输出摘要是否相同，以及相同次序的 off/fused/single。汇总脚本的 hits 与 misses 是八个 rank 合计，retained 只计回调结束落在该 rank 连续 T6/K5 去首尾各三步的部分。不要把各 rank 的编译时间累加成整步耗时。Triton 时间单位为微秒，仅覆盖编译器计时的阶段。
- 两组有先后次序，后跑变快可能受缓存和主机状态影响。若慢步没有编译回调，只降低对该段 Triton JIT 的怀疑。CANN 动态选核、算子首次加载和内存访问仍需区分。dummy 若未重现真实权重的慢步，保留该限制，不发布加速比。

## 04Z 四个普通请求

复用 04H 镜像与 Triton 卷，保持同一放置和原 04Y 的前四个请求。仅用 dummy。先 control 再 one，两个进程各一次，各自独立执行 64 输出 canary 及 4 个 256 输出请求。两个进程都不挂 Triton 回调，不运行交叉对照、评测或 profiler。每容器 600 秒，单一编译子进程 60 秒，失败时停止，不拉长时限，不重试。

```bash
set -euo pipefail
: "${IMG_H:?04H 镜像}" "${DEVICES:?八个设备}" "${NODES:?原放置参数}"
: "${MODEL_DIR:?1214 目录}" "${ROUND:?新轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
docker image inspect --format '{{.Id}}' "$IMG_H"
for MODE in control one; do
  case "$MODE" in
    control) OUT="runs/ep8-04z-control-r$ROUND" ;;
    one)  OUT="runs/ep8-04z-one-r$ROUND" ;;
  esac
  [[ ! -e "$OUT" ]]
  ./bench8.sh run --soc a2 --version 0.35 --offline --image "$IMG_H" \
    --devices "$DEVICES" --model "$MODEL_DIR" --weights dummy \
    --profiles fast-qb-wo-overlap-ep --kernel-cores 20 --engram-nodes "$NODES" \
    --hccl-mode inherit --sum-method native --draft graph --seed 77 \
    --temperature 1 --memory 0.90 --context 8192 --lengths 128,2048 \
    --tokens 256 --repeat 2 --triton-cache \
    --compile-probe "$MODE" --timeout 600 --output "$OUT"
  D="$OUT/fast-qb-wo-overlap-ep"
  if grep -Eq 'Failed to execute dump json|NPUGraph: ERROR' "$D/engine.log"; then
    echo 'capture or dump error' >&2
    exit 1
  fi
  python3 -B deploy/ascend/compile_summary.py "$D" "$MODE"
done
```

control 保留原配置。one 仅编译上述 DynamicQuant 一个形状，保持进程隔离及所有核验。要求 8 个 rank 均重选并通过样本核验，否则记录失败。摘要应显示 listener=false，不据此报告零回调。回报每组的初始化、编译秒数，各长度和种子的 mean、P95、max、平均接受长度，以及四对输出摘要是否一致。与 04Y 的四个普通请求分开报告。进程次序、缓存和主机状态可能影响结果，不对单次跨进程差异做因果归因。
