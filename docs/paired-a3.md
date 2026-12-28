# A3 任务 05 · 在 16 个设备上分别验证两个八路实例

**当前暂停。以下步骤仅在收到明确的恢复指令后执行。** 届时先确认 05A 的设备窗口。 每个实例固定 TP8、8 个进程，专家用 EP8 或纯 TP8。最终比较同一组八个设备独占时的 BS=1 完整 decode step，分别报告两种输入长度。双组并行用于快速筛选和测量干扰，两组吞吐不相加。A2 按[任务 04](agent-next.md)独立继续。每一阶段先记录结果，满足条件后直接下一项。

## 05A 离线准备

设备已有业务、显存占用不明或通信端口冲突时，停止该组设备操作。不要重置设备、停止服务、清理其他任务、尝试抢占端口或关闭容器安全限制。设备恢复可用后先确认分配和占用，再按 05A 复核设备及通信域。遇到容器线程启动失败，请使用管理员批准的兼容运行时配置。记录实际生效的配置，保持各组一致。

等待期间，只需在已有权限的存储范围内为 dummy 准备 1214 的四个原始文件。优先使用现有只读快照，或将下列四个文件放入独立的元数据目录，并在来源与目标端核对文件大小和摘要。暂不搬运完整权重。1017 与 1214 分开记录，不能相互替代。未获准读取 1214 时记录缺项，设备可用后仍能先做 05A 和 05B。原始文件、映射与路径均保留在本地。

```bash
set -euo pipefail
: "${MODEL_DIR:?1214 元数据目录或已有快照}"
python3 -B - "$MODEL_DIR" <<'PY'
import hashlib, sys
from pathlib import Path
sys.path.insert(0,'deploy/ascend')
from weights import DUMMY_FILES, dummy_snapshot
root=Path(sys.argv[1])
dummy_snapshot(root)
for name in DUMMY_FILES[:4]:
    data=(root/name).read_bytes()
    print(name, len(data), hashlib.sha256(data).hexdigest())
PY
```

只做上述检查不启动容器或设备。确认元数据、设备与运行时分别就绪，真实权重留到 05F 前复核。05A 之初若只有一组获准，先记录该组独占快测，另一组及交叉验证标为待测。双组步骤仍要求两个互斥且获准的八路组。

## 05A 设备与无模型对照

1. 在 A3 确认已分配且空闲的 8 张双 DIE 卡。用 `npu-smi info`、`npu-smi info -m`、`npu-smi info -t topo` 和设备节点核对 NPU、Chip、Logic ID 与 Phy-ID。排除 MCU。记录每张卡的一对 DIE 以及同板、跨板链路。只在本机保存原始拓扑及设备和 CPU 编号。每端都要能看到完整的八个逻辑设备。只处理本次获准的设备，遇到占用或映射不明时停在设备核对。
2. 按实际拓扑把八张卡分为两个四卡组，优先组内高速互连且均衡。每张卡两个 DIE 相邻放入同组。按容器运行时实际所需的设备编号设 `GROUP_A`、`GROUP_B`，各 8 个互异的十进制整数，用逗号分隔。避免从连续编号推断物理配对。按运行时核对容器内两个进程组的设备映射互斥。A3 基础镜像为 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler`。本地别名用 `BASE_A3` 指定。禁止复用 A2 的组装镜像。
3. 在 A3 仓库根目录使用 Bash。先做两次单组独占，再在相同分组同时启动两个独立八路探针。每次均无模型、无编译。两组使用独立输出目录和容器，torchrun 各自用 standalone。先检查镜像生效的 HCCL 环境。若并行通信域不受支持或未确认，跳过并行启动的两行及随后的 wait，后续只跑串行。若运行时不能隔离可见设备，或发现 HCCL 地址、共享内存冲突，只保留独占结果并记录失败，不停止其他作业。

```bash
set -euo pipefail
umask 077
: "${GROUP_A:?第一组}" "${GROUP_B:?第二组}" "${ROUND_A3:?新整数轮号}"
export GROUP_A GROUP_B ROUND_A3
python3 -B - <<'PY'
import os,sys
sys.path.insert(0,'deploy/ascend')
from host import devices
a,b=(devices(os.environ['GROUP_'+key]) for key in 'AB')
if set(a)&set(b):raise SystemExit('两个八路组有重复设备')
n=os.environ['ROUND_A3']
if not n.isascii() or not n.isdecimal() or len(n)>5:raise SystemExit('轮号限五位数字')
PY
export A3_OUT="runs/a3-05-r$ROUND_A3"
mkdir -p runs
mkdir -m 700 "$A3_OUT"
common=(--soc a3 --version 0.35 --offline --timeout 600)
if [[ -n "${BASE_A3:-}" ]]; then common+=(--base-image "$BASE_A3"); fi
run_quick_a3() {
  local tag=$1 devices=$2
  env -u MODEL_DIR -u IMAGE -u BASE_IMAGE ./bench8.sh quick-check "${common[@]}" \
    --devices "$devices" --output "$A3_OUT/$tag" >"$A3_OUT/$tag.log" 2>&1 || return 1
  python3 -B deploy/ascend/feedback.py --quick "$A3_OUT/$tag" \
    --round "$ROUND_A3" --dest "$A3_OUT/brief/$tag"
}
run_quick_a3 solo-a "$GROUP_A"
run_quick_a3 solo-b "$GROUP_B"
run_quick_a3 pair-a "$GROUP_A" & pa=$!
run_quick_a3 pair-b "$GROUP_B" & pb=$!
status=0
wait "$pa" || status=1
wait "$pb" || status=1
test "$status" = 0
```

逐项比较 `quick.json` 中 32 次样本的各 rank P50 和 P95。报告每组最慢逻辑 rank 的 P50，按同一分组对比并行与独占的比值，另列 88 次归约总时长、H2D、设备内拷贝、Wo_B、W1、W2。保留四份简报的标签和摘要对应关系。若两组启动重叠但测量是否重叠未知，写明并行启动。不得据此申报并跑下的正式成绩。

**首批记录** 写明 A3、轮次、05A、Git 修订、镜像版本、两组均为 4 卡 8 DIE 或实际分组方式、成功或失败项、上述时长、是否具备 1214 W4A8 的四个配置文件及完整 83 分片。无需给出路径、地址或原始日志。先保留结果，暂不加载真实权重。下一阶段在相同分组上做通信和 dummy 筛选。

## 05B 独占比较两种物理布局

沿用上面的 Bash 环境、设备次序、基础镜像和输出根目录。已完成 05A 不重跑。导出过的四个目录齐全时执行第一条复算。缺并行对照时记录原因，跳过第一条。四张卡各用两颗 DIE 记为 compact，八张卡各用一颗 DIE 记为 spread。脚本按已核实的每对第一个和第二个设备拆出两个 spread 组。检查预览中的设备顺序，核对拓扑确实支持两种八路组网。若有布局不可用，只用已核实的一组手动执行相同命令。

```bash
python3 -B deploy/ascend/paired910.py interference --root "$A3_OUT"
export GROUP_A GROUP_B A3_OUT ROUND_A3
if [[ -n "${BASE_A3:-}" ]]; then export BASE_A3; fi
pair=(python3 -B deploy/ascend/paired910.py)
"${pair[@]}" topology --root "$A3_OUT/topology"
"${pair[@]}" topology --root "$A3_OUT/topology" --execute
```

四次均独占运行，先 compact-a，再 spread-a、spread-b，最后 compact-b。使用[同一条投影与归约链](quick-ep8.md)，无整模权重。读 `topology/observations.json`。每组列出原路由联合用时 `route_reduce`、`route_reduce2` 的八路最大 P50 均值，再看最大 P95、均衡路由联合用时和 `reduce_link`。保留四组结果及不稳定项。优先选择两组均表现较好的布局，另一种布局仍保留一次整步对照。微测不能换算成完整 step。两次路由联合用时差异较大时先检查当时的设备占用和主存传输。

在 05B 的独占对照都结束后，选一个仍获准使用的空闲设备，按[共享专家上下投影](micro-910.md#共享专家上下投影)补一份 A3 自动网格结果。设置 `SOC=a3`，使用 A3 的独立轮号。已有同一版的该项结果可复用。不可与八路计时同时运行。该项未通过时记录错误，保持原引擎配置完成后续八路实验。

## 05C 两组交换候选

设置 `LAYOUT` 为上一步选出的 compact 或 spread，设置 `MODEL_DIR` 为 [1214 配置目录](quick-ep8.md#04b--真实八路通信dummy-性能筛选)。只需四份元数据，主干 40 层、草稿 3 层及八路通信保留。每组会建立完整设备张量，主机 Engram 表缩小。确认每个进程组只可见分配给自己的 8 个设备，主存、HBM、共享内存与磁盘均有余量。统一构建一次。勿在测量中途切 Git 版本、覆盖镜像标签或后台编译。

```bash
: "${MODEL_DIR:?1214 配置目录}" "${LAYOUT:?compact 或 spread}"
export MODEL_DIR LAYOUT
export IMAGE_A3="dsv41-8rank:a3-05-$(git rev-parse --short HEAD)"
common=(--soc a3 --version 0.35 --offline)
if [[ -n "${BASE_A3:-}" ]]; then common+=(--base-image "$BASE_A3"); fi
env -u MODEL_DIR -u BASE_IMAGE ./bench8.sh build "${common[@]}" --suite tail \
  --image "$IMAGE_A3" --build-jobs 8
parallel=()
if [[ "${PAIR_OK:-0}" == 1 ]]; then parallel=(--parallel); fi
screen=("${pair[@]}" screen --layout "$LAYOUT" "${parallel[@]}")
"${screen[@]}" --compare profiles --root "$A3_OUT/profiles"
"${screen[@]}" --compare profiles --root "$A3_OUT/profiles" --execute
```

当 05A 两个并行任务成功且无明显争用、所选布局的设备隔离和通信域已核实时，在上述命令前设置 `PAIR_OK=1` 使用双组。否则保留串行。尤其是 spread 两组共享物理卡，须看独占复核。并行时两端预热后，每个请求前在已挂载的各自结果目录等待双方就绪，限时 300 秒。等待不计入 step。记录的重叠比例是同机两次请求墙钟区间交集各占自身的比例，含提交及结果提取。它不能表明计算和通信重叠了多少。失败时等待另一组结束，不进入下一轮。保留失败日志，确认可用后用新目录去掉 `--parallel` 串行复测，不重启整套。

- 第一轮 a0 是 `fast-qb-wo-overlap-ep`，b1 是 `fast-qb-wo-tail-ep`。第二轮 a1 和 b0 交换。只算 a0 对 a1、b0 对 b1。输出 256，重复 2 次，分别看 L128 和 L2048。正的 `observed_reduction_pct` 表示方案 1 用时更少。每组按两个长度的 mean 等权比较，兼看 P95，结果方向不同时独占复核两个候选。检查实际网格、回退、加载和显存。
- 仅当物理和有效资源均达到 24 Cube / 48 Vector 时，在胜出 EP 组上用 `--compare grid` 做相同交叉，0 为 24，1 为 20。否则沿用 auto，记录实际限制。普通筛选不采 profiler。单组结果缺失时先保留已完成组的简报。两组同时运行的结果只用于筛选。
- 每个目录的 `observations.json` 来自全部 rank 样本或请求审计。用同样参数把 `--execute` 换成 `--analyze` 可在 CPU 上复核。原始 `local.json`、`plan.json`、脚本预览、时钟标记和日志只保留在本地。

```bash
: "${EP_WIN:?填上轮 EP 组名}"
"${screen[@]}" --compare grid --candidate "$EP_WIN" --root "$A3_OUT/grid" --execute
```

## 05D 独占整步与通信

将 `BEST8` 和 `OTHER8` 分别设为 05B 两种布局各自表现最好的一组，沿用其核实过的顺序。设 `GRID` 为 05C 选出的 auto、20 或 24。以下每次只在一组设备上启动一个实例。先在两种布局独占复核同一候选，使用与 05C 同样的 256 × 2 口径，再选实际 step 较短的一组。若只有一种有效布局只做第一条。若 05C 有分歧，先在同一组补另一个 EP 候选。比较同分组同配置的独占和并行结果，报告双长度 mean 和 P95 的差值。

```bash
: "${BEST8:?首选八设备}" "${GRID:?网格}"
engine=("${common[@]}" --image "$IMAGE_A3" --lengths 128,2048
        --memory 0.90 --context 8192 --draft graph --temperature 1.0 --seed 77)
short=("${engine[@]}" --model "$MODEL_DIR" --weights dummy --tokens 256 --repeat 2 --kernel-cores "$GRID")
./bench8.sh run "${short[@]}" --profiles "$EP_WIN" --devices "$BEST8" --output "$A3_OUT/solo-first"
if [[ -n "${OTHER8:-}" ]]; then
  ./bench8.sh run "${short[@]}" --profiles "$EP_WIN" --devices "$OTHER8" --output "$A3_OUT/solo-other"
fi
```

根据独占结果更新 `BEST8`。仅在满足[单通信域和 AIV 条件](agent-bench8.md#无权重八路通信对照)时做下面的通信对照。两组并行期间禁止强开 AIV。先测 88 次连续归约、穿插计算的增量及数值，核对各 rank、跨次重放、精确整数样本和浮点误差。仅在检查通过且联合链有收益时，追加最后一条 dummy。对照上一段同组 `inherit/native`。AIV 与固定顺序求和是组合变化，若有收益再补 `--hccl-mode aiv --sum-method native` 拆分。实验通信模式不修改默认设置。

```bash
probe=("${common[@]}" --devices "$BEST8" --timeout 1200)
env -u MODEL_DIR ./bench8.sh comm-check "${probe[@]}" --comm-precision --output "$A3_OUT/comm"
python3 -B deploy/ascend/feedback.py --comm "$A3_OUT/comm/comm.json" --soc a3 --round "$ROUND_A3"
env -u MODEL_DIR ./bench8.sh quick-check "${probe[@]}" --ep-chain aiv-gather --output "$A3_OUT/chain-gather"
```

```bash
./bench8.sh run "${short[@]}" --devices "$BEST8" --profiles "$EP_WIN" \
  --hccl-mode aiv --sum-method gather --output "$A3_OUT/solo-gather"
```

## 05E 并行策略与原生对照

仍用 `BEST8`。先用 `--suite layout` 测纯 TP8 与 EP8 tail，核对 W2 物理 K 和峰值内存。探针为 K288 时纯 TP8 使用 add，为 K320 时使用 tail-dq。若 TP8 占优，须用该布局的 native 作为配对基线。再用获胜方案与同机原生对照各跑一次正式长度的 dummy，先候选后原生。若切换通信策略，保留原通信配置的对照，不能把改变了通信的 native 标作原厂默认。

```bash
./bench8.sh run "${short[@]}" --devices "$BEST8" --suite layout --output "$A3_OUT/layout"
```

```bash
: "${WINNER:?独占胜出组名}"
case "$WINNER" in
  fast-qb-wo-overlap-ep|fast-qb-wo-tail-ep) native=native-ep ;;
  fast-qb-wo-tail-dq|fast-qb-wo-add) native=native ;;
  *) exit 2 ;;
esac
grid_arg=(--kernel-cores "$GRID")
if [[ "$WINNER" == fast-qb-wo-add ]]; then grid_arg=(); fi
final=("${engine[@]}" --devices "$BEST8" --profiles "$WINNER,$native" "${grid_arg[@]}"
       --tokens 512 --repeat 3 --diagnose)
./bench8.sh run "${final[@]}" --model "$MODEL_DIR" --weights dummy --output "$A3_OUT/final-dummy"
```

有异常时优先复算已有数据。只为定位未解释的差距，给单个 dummy 候选另开目录加 `--rank-trace`，在正式请求后单独采八路数据。比较 T6、T5、图间和图外、worker 入口偏斜、88 处通信及慢 rank。归约计时可能包含等待，阶段与算子不可直接相加。

## 05F 真权重验收

确认独占 dummy 已通过运行和覆盖检查，完整 1214 W4A8、主存和磁盘就绪后执行。确认 `MODEL_DIR` 指向完整模型，若此前为元数据目录，单独设置 `REAL_MODEL_DIR`。两组真权重按序加载，禁止并发。优先同一镜像一次跑完候选和原生。若另一个通信配置在独占对照里确实更快，只为该配置另开目录验证，有配对时注明通信条件。缺分片时停在 dummy 并记录缺项。

```bash
evaluation=()
if [[ -n "${EVAL_IDS:-}" ]]; then evaluation=(--eval-prompts "$EVAL_IDS"); fi
real=("${final[@]}" --model "${REAL_MODEL_DIR:-$MODEL_DIR}" --weights real "${evaluation[@]}")
./bench8.sh run "${real[@]}" --output "$A3_OUT/final-real"
```

仅在 05D 的 AIV 加 gather 组合有独占整步收益、通信和数值检查通过且拓扑支持时，对胜出的 EP 配置补做以下两项。先验证 dummy 的候选与原生，再用同一对做真实验收。一次 run 内两个 profile 的归约设置相同。不同通信设置间的差异单列，保留默认通信的 native 结果。未达到条件时跳过这两项。

```bash
[[ "$WINNER" == "$EP_WIN" ]]
alt=(--hccl-mode aiv --sum-method gather)
./bench8.sh run "${final[@]}" "${alt[@]}" --model "$MODEL_DIR" --weights dummy --output "$A3_OUT/final-dummy-gather"
./bench8.sh run "${real[@]}" "${alt[@]}" --output "$A3_OUT/final-real-gather"
```

评测输入按 [04D](quick-ep8.md) 的本地固定 GSM8K-200，所有计时结束后复用引擎。没有输入则精度待测。明确区分 canary、贪心重放、GSM8K 逐题翻转、解析失败和随机接受长度。只要有拒绝项，保留结果并标为观测。命令因数值拒绝返回非零时单独执行下列审计，缺组加 `--profiles` 指定已完成组。每阶段都可将 `RUN` 设为一个具体的引擎输出目录，分别保留简报。

```bash
python3 -B deploy/ascend/feedback.py --run "${RUN:?一个完整或部分引擎目录}" \
  --brief --round "$ROUND_A3" --dest "$A3_OUT/brief"
```

A2 和 A3 各自记录代际、修订、镜像版本、布局、并发状态、实际网格、并行与通信参数、权重类型、L128/L2048 的 mean、P50、P95、实际接受长度、实测 decode tok/s、4661 除以 mean_ms 的折算值和 HBM。只对同机同布局、同通信、同镜像、同权重的完整配对发布通过验证的加速比。单卡裁剪值、两组总吞吐、通信链和 dummy 都不能充当真实八路成绩。
