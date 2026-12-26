# 任务 02F · A2 八卡筛选纯 TP8 与 EP8

用同一台 8 × 910B3、同一镜像和同一套 1214 W4A8 权重，测两个候选的单请求解码步时和各 rank 的归约间隔。**本轮最多加载两次模型。** 已有完整结果就直接导出。保留在跑的任务，等设备空闲再开始。只在有权限、已分配的设备上执行。[环境和回滚说明](agent-bench8.md)供查阅。

## 先复用已完成的通信测试

若 02E.1 的六条精度记录尚未完整导出，按原轮号从现有文件生成一份紧凑摘要。已完成则跳过。无需重测、加载权重或重建。缺少该文件不影响 02F。

```bash
: "${COMM_OUT:?已有精度探针结果目录}" "${COMM_ROUND:?原通信轮号}"
python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 --round "$COMM_ROUND"
```

用 `python3 -m json.tool` 在本地复核。确认有六条记录，顺序为 `aiv, aiv-fp32, aiv-gather, aiv-gather, aiv-fp32, aiv`。保留失败结果。不得把探针的通信配置带入本轮模型。

## 02F 只跑下列两组

在仓库根目录使用 Bash。确认八个设备、内存、磁盘空间和重组后的 Engram 表均满足[八卡要求](agent-bench8.md)。基础镜像为 `quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler`。保持原有通信环境。不要临时设置 AIV 或确定性开关。

| CANN 预检得到的 W2 物理 K | 纯 TP8 | EP8 |
|---|---|---|
| 320 | `fast-qb-wo-tail-dq` | `fast-qb-wo-tail-ep` |
| 288 | `fast-qb-wo-add` | `fast-qb-wo-tail-ep` |

`--suite layout` 在加载前按探针选一行。K=288 时的纯 TP8 缺少双量化和 tail 等优化，单独标明实现差异。预检失败就停，不手工指定 K。稠密层两组都是 TP8。EP8 须确认连续归属、AllGather 和 40+3 层覆盖。

```bash
set -eu -o pipefail
: "${MODEL_DIR:?1214 模型目录}" "${DEVICES:?已分配的八个逻辑设备}" "${ROUND:?新整数轮号}"
common=(--soc a2 --version 0.35 --offline --devices "$DEVICES"
        --hccl-mode inherit --sum-method native --kernel-cores auto
        --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --temperature 1.0
        --context 8192 --memory 0.90 --draft graph --diagnose --rank-trace --record-routes)
OUT="runs/layout-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
env -u MODEL_DIR ./bench8.sh plan --suite layout "${common[@]}"
status=0
./bench8.sh all --suite layout "${common[@]}" --model "$MODEL_DIR" \
  --build-jobs "${BUILD_JOBS:-8}" --output "$OUT" || status=$?
printf 'exit=%s output=%s\n' "$status" "$OUT"
```

- 核对 `plan.json` 中预检后的 `profiles`、`image_revision` 及 `check/done.json` 中的 `tp8_w2_k`。CPU 配额较小时调低 `BUILD_JOBS`。每个候选只启动一个独立引擎，诊断请求在正式计时之后执行。
- 不跑其他套件、通信消融或精度题集。遇到设备、内存、逐值检查或采集错误时保留已有数据，查明首个错误发生的组、阶段和类型。问题解决后，仅对未完成组使用 `run --image 原计划中的镜像名 --profiles 单个未完成组名`，沿用 `common` 和模型目录，指定全新输出目录，核实镜像 ID 与原计划一致。若需换构建，单列结果。
- 贪心或重放不一致导致非零退出时，仍按下节导出。不要为此重新加载。若未完成任何一组，只记录失败原因。

## 每组生成一份观测摘要

设 `OUT` 为实际结果目录，`ROUND` 为本轮整数编号。保持两组轮号一致。先在本地复核各组的计时和诊断是否完整。以下命令只读取已有结果，跳过缺少引擎完成标记的组。若某组的算子解析或导出失败，先保留错误，继续处理另一组。

```bash
: "${OUT:?实际结果目录}" "${ROUND:?本轮整数编号}"
for profile in fast-qb-wo-tail-dq fast-qb-wo-add fast-qb-wo-tail-ep; do
  if [[ -f "$OUT/$profile/done.json" ]]; then
    python3 deploy/ascend/feedback.py --run "$OUT" --round "$ROUND" \
      --profiles "$profile" --assessment observe --brief || printf '导出失败 %s\n' "$profile" >&2
  fi
done
```

`--brief` 在完整审计后筛出数字摘要，保留失败标记。各组的完整记录、逐区间矩阵和算子表留在本地。只需复核生成的摘要，保留原始文件名和字节内容。不要提供原始日志、路由样本、输入输出、设备标识或路径。

## 判读顺序

1. 分别看 L128 和 L2048。主指标为 rank 0 每请求去首尾各三步后的稳态 T6K5 入口间隔，汇总 mean 和 P95。同时比较实际 decode TPS、接受长度及 `4661 / mean_ms` 折算吞吐。另列加载秒数、峰值显存、核数和原生回退。若八个 rank 的网格相同，简表只保留一份。
2. 独立诊断先看各 rank 的路由一致性、最忙分片触及的专家数，再看全步及主干 FFN 的平均本地间隔、逐段最大值与均值之差、平均归约时长和最慢次数分布。差额含等待偏移，不能加到归约时长上。事件、路由和算子采集来自不同请求，详见[判读方法](tail-910.md#怎样看负载差和通信)。
3. 本轮只筛选实现。缺少同布局原生组时 `greedy_match` 为 `null`，即使失败列表为空也不能据此宣布加速通过。单组摘要的最低步时只覆盖该组。选出候选后再做同构建、同布局原生对照、贪心检查、真实接受长度和 GSM8K。
