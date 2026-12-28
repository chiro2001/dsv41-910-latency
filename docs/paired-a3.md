# A3 任务 05 · 在 16 个设备上分别验证两个八路实例

**05A 先执行。** 每个实例固定 TP8、8 个进程，专家用 EP8 或纯 TP8。最终比较同一组八个设备独占时的 BS=1 完整 decode step，分别报告两种输入长度。双组并行用于快速筛选和测量干扰，两组吞吐不相加。A2 的 04F 单独继续。

## 05A 设备与无模型对照

1. 在 A3 确认已分配且空闲的 8 张双 DIE 卡。用 `npu-smi info`、`npu-smi info -m`、`npu-smi info -t topo` 和设备节点核对 NPU、Chip、Logic ID 与 Phy-ID。排除 MCU。记录每张卡的一对 DIE 以及同板、跨板链路。只在本机保存原始拓扑及设备和 CPU 编号。每端都要能看到完整的八个逻辑设备。只处理本次获准的设备，遇到占用或映射不明时停在设备核对。
2. 按实际拓扑把八张卡分为两个四卡组，优先组内高速互连且均衡。每张卡两个 DIE 相邻放入同组。按容器运行时实际所需的设备编号设 `GROUP_A`、`GROUP_B`，各 8 个互异的十进制整数，用逗号分隔。避免从连续编号推断物理配对。按运行时核对容器内两个进程组的设备映射互斥。A3 基础镜像为 `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3-openeuler`。本地别名用 `BASE_A3` 指定。禁止复用 A2 的组装镜像。
3. 在 A3 仓库根目录使用 Bash。先做两次单组独占，再在相同分组同时启动两个独立八路探针。每次均无模型、无编译。两组使用独立输出目录和容器，torchrun 各自用 standalone。若运行时不能隔离可见设备，或发现 HCCL 地址、共享内存冲突，只保留独占结果并记录失败，不停止其他作业。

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
