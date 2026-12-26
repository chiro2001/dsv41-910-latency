# 任务 02G、02H、02I · A2 八卡 EP8 逐项对照

在同一台 8 × 910B3、同一个 vLLM-Ascend 0.35 openEuler 镜像、同一套 1214 W4A8 权重上，按 **02G → 02H → 02I** 顺序各执行一次。仅用已有授权内的空闲设备和机时，保留其他作业。开始前核对已完成和正在运行的组。若暂时无卡，先整理已有数据并记录状态。每项完成后先提供脱敏摘要，再继续下一项，无需等待逐项确认。

| 优先级 | 本轮问题 | 真实模型配置 | 最多加载 |
|---|---|---|---:|
| 02G | 固定构建与归约后，共享并行和尾部融合各省多少？ | 原生 EP8、core-ep、overlap-ep、tail-ep，继承通信环境 | 4 |
| 02H | 固定顺序 FP32 求和能否改善重放稳定性和步时？ | 原生 EP8 与 overlap-ep，均用 AIV、BF16 AllGather 和固定顺序 FP32 求和 | 2 |
| 02I | FP32 AllReduce 与固定顺序求和相比如何？ | 原生 EP8 与 overlap-ep，均用 AIV、FP32 AllReduce | 2 |

每项单独使用一个新整数轮号。同一项的所有组共用该轮号。只在上一项释放设备后运行下一项。总计至多八次模型加载，**不按提交循环，不重跑旧套件**。机时不足时优先保留 02G 的原生、overlap 和 tail，记录未执行组。各项均限定 BS=1、DSpark K5、T6 主干与 T5 草稿图、真实拒绝采样。维持 EP8 连续专家归属、原有模型精度及回退检查。

## 先取已有结果，不占用设备

02F 已完成的两组只需补齐各自的精简数字摘要，保留原轮号。重点是每个长度的全步与主干 FFN 的平均间隔、逐段最大与均值差、归约时间、八个 rank 的最慢次数分布、路由负载与首个重放差异。02E.1 的六条通信记录也只读现有结果。已有完整摘要时直接复用，缺少某项时单列原因。**不因旧摘要缺失重复加载、重编或重新测试。**

```bash
# 变量指向已完成的结果目录和原整数轮号。分别处理存在的记录。
if [[ -n ${LAYOUT_OUT:-} && -n ${LAYOUT_ROUND:-} ]]; then
  for p in fast-qb-wo-tail-dq fast-qb-wo-add fast-qb-wo-tail-ep; do
    [[ -f "$LAYOUT_OUT/$p/done.json" ]] || continue
    python3 deploy/ascend/feedback.py --run "$LAYOUT_OUT" --profiles "$p" \
      --round "$LAYOUT_ROUND" --assessment observe --brief || printf '旧组导出失败 %s\n' "$p" >&2
  done
fi
if [[ -n ${COMM_OUT:-} && -n ${COMM_ROUND:-} && -f "$COMM_OUT/comm.json" ]]; then
  python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 \
    --round "$COMM_ROUND" || printf '旧通信记录导出失败\n' >&2
fi
```

## 准备与执行

按[八卡说明](agent-bench8.md)核对授权、拓扑、八张卡、模型目录、Engram 主机卸载、共享内存和跟踪磁盘空间。基础镜像固定为 `quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler`。在仓库根目录的 Bash 会话中执行。优先复用功能齐全且对应同一执行代码的 02F 镜像，核对镜像 ID、构建版本与功能标签。若需构建，仅为三项共建一次。用项目独立镜像名，不覆盖其他工作的镜像。

```bash
set -euo pipefail
: "${MODEL_DIR:?1214 模型目录}" "${DEVICES:?已分配的八个逻辑设备}"
BASE=quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler
BENCH_IMAGE=${BENCH_IMAGE:-dsv41-8rank:ep8-02g-$(git rev-parse --short HEAD)}
GROUP_G=native-ep,fast-qb-wo-overlap-ep,fast-qb-wo-tail-ep,fast-qb-wo-core-ep
PAIR=native-ep,fast-qb-wo-overlap-ep
common=(--soc a2 --version 0.35 --offline --base-image "$BASE" --image "$BENCH_IMAGE"
        --devices "$DEVICES" --kernel-cores auto --draft graph
        --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --temperature 1.0
        --context 8192 --memory 0.90 --diagnose --rank-trace --record-routes)
env -u MODEL_DIR ./bench8.sh plan "${common[@]}" --profiles "$GROUP_G" \
  --hccl-mode inherit --sum-method native
if ! docker image inspect "$BENCH_IMAGE" >/dev/null 2>&1; then
  ./bench8.sh build "${common[@]}" --profiles "$GROUP_G" --build-jobs "${BUILD_JOBS:-8}"
fi
BENCH_ID=$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")
```

### 02H、02I 各自的前提

02G 不依赖旧通信数据。对 02H 和 02I 分别核实[引擎归约适用条件](agent-bench8.md#引擎内归约选项)，包括单机对称拓扑和无多通信域并发冲突。使用同一环境已有的 02E.1 原始 `comm.json`。下方命令在加载前复核对应方法的两次独立启动、连续与穿插计算、八个 rank、浮点重放与参考差异。缺少或未通过时跳过该方法，保留原因，继续检查另一项。禁止把不稳定的普通 AIV BF16 SUM 带进模型。

### 每次只运行一项

按序将 `TASK` 设为 `02G`、`02H` 或 `02I`，分别设置新的 `ROUND`。执行通信组前先确认 02G 的 overlap 基线完整可读。每项先核对计划，再串行运行。保留打印的 `OUT`，随即按下一节导出。

```bash
: "${TASK:?本次任务编号}" "${ROUND:?本次新整数轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
case "$TASK" in
  02G) profiles=$GROUP_G; mode=inherit; method=native ;;
  02H) profiles=$PAIR;    mode=aiv;     method=gather ;;
  02I) profiles=$PAIR;    mode=aiv;     method=fp32 ;;
  *) printf '未知任务\n' >&2; exit 2 ;;
esac
if [[ "$method" != native ]]; then
  python3 - "${COMM_OUT:?已有通信结果目录}/comm.json" "aiv-$method" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, 'deploy/ascend')
from feedback import communication
rows = communication(Path(sys.argv[1]))
selected = [r for r in rows if r['mode'] == sys.argv[2]]
flags = ('consistent_across_passes', 'fp_replay_stable', 'fp_ranks_equal',
         'spaced_fp_replay_stable', 'spaced_fp_ranks_equal', 'same_result_with_compute')
if len(rows) != 6 or len(selected) != 2 or not all(
        r['world'] == 8 and r['reduces'] == 88 and all(r.get(k) is True for k in flags)
        and r.get('fp_ref_mismatches') == r.get('spaced_fp_ref_mismatches') == 0
        for r in selected):
    sys.exit('该方法缺少合格的八路精度对照，跳过本项')
PY
fi
[[ "$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")" == "$BENCH_ID" ]]
args=("${common[@]}" --profiles "$profiles" --hccl-mode "$mode" --sum-method "$method")
env -u MODEL_DIR ./bench8.sh plan "${args[@]}"
OUT="runs/ep8-${TASK}-r${ROUND}"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --output "$OUT" || status=$?
printf 'task=%s round=%s exit=%s output=%s\n' "$TASK" "$ROUND" "$status" "$OUT"
```

- 若已有结果目录，先核对原计划和进度。不要覆盖或全组重启。若需补未完成组，只用原镜像、相同参数、未完成的组名和新目录。跨目录只做观测，不伪造配对。
- 设备、内存、通信预检、算子校验、采集失败时先保留首个错误的组和阶段，停止有相同障碍的后续加载。因贪心或重放差异导致汇总非零退出时保留结果、导出失败标记，不反复加载。02G 自身的重放差异正是后续精度对照要检查的问题。
- 未完成任务应标明待机、已开始、完成组或阻塞原因。三个任务结束后停止，本轮不增加其他布局、精度题集或额外模型加载。

## 每项完成后导出

优先在一个精简包中保留同轮配对结果。未完成全部组时，仅对有完成标记的组做联合审计。若联合审计无法导出，逐组保留可用数据，说明哪个配对缺失。

```bash
: "${OUT:?本项输出目录}" "${ROUND:?本项轮号}" "${profiles:?本项组名}"
IFS=, read -r -a requested <<< "$profiles"
done_groups=()
for p in "${requested[@]}"; do
  if [[ -f "$OUT/$p/done.json" ]]; then done_groups+=("$p"); fi
done
if (( ${#done_groups[@]} )); then
  names=$(IFS=,; printf '%s' "${done_groups[*]}")
  export_args=(--run "$OUT" --round "$ROUND" --assessment observe --brief)
  if ! python3 deploy/ascend/feedback.py "${export_args[@]}" --profiles "$names"; then
    for p in "${done_groups[@]}"; do
      python3 deploy/ascend/feedback.py "${export_args[@]}" --profiles "$p" || printf '导出失败 %s\n' "$p" >&2
    done
  fi
fi
```

## 如何判读

1. 两个输入长度分别报告 rank 0 每请求去首尾各三步的 **mean step、P95、样本数**。按 step 均值排序。保留实际 TPS、接受长度、峰值显存、加载秒数和原生回退。按种子核对步时差方向，报告三次中改善的次数。不要以接受长度或实际 TPS 单独评价实现。
2. 02G 比较 core → overlap、overlap → tail 以及各组相对原生的变化。02H 与 02I 分别对照 02G 同名组，注明同时改变了 HCCL 展开和求和方法。02H 对 02I 才是固定 AIV 后的两种算法对照。替换归约的原生组不能代表默认官方路径。
3. 核对同布局 canary、两长度贪心重复与首差、同种子输出和接受计数。核验 T6/T5 的 81/7 处隐藏状态归约，采用三档主干图时捕获共 243 处，单步只走一档。任何精度异常保留原始失败判定，未经完整质量验证仅作筛选。
4. 诊断另列主干与草稿事件、路由一致性、最忙分区、88 个归约区间的全步和主干 FFN 统计。区分等待与传输，不能重复相加。仅提供经审阅的数字、任务编号、轮号、版本和状态。原始轨迹、路由索引、输入输出、设备标识及路径保留在测试端。
