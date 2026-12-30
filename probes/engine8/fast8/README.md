# 910C 八路图内融合与 BF16 分块规约

实验限定同机八个 910C DIE、24 核配置、vLLM-Ascend 0.35、1214 W4A8 dummy、TP8 + EP8、BS=1 和 DSpark K=5。使用真实拒绝采样。预填充及图外求和保留 HCCL。模型精度、真实路由分布和多请求吞吐尚未验证。910B3 的独立分块通信测试出现超时，保持原生路径。

## 计算与同步

- 门控核接收注意力输出的规约结果，在 mHC 和门控投影后直接生成 Top6、专家位图和激活量化数据，复用原有的[位图 W1](../ep_bitmap/README.md)。保留逐行视觉偏置。每次捕图检查 40 层生产和消费配对。
- 在 TP 组的 T6、T5 图内，将连续 BF16 隐状态按 16 个向量块切分。各块错开目标顺序，直接发送给七个接收者。每个接收者按相邻 rank 配对，每级加法舍入 BF16。双缓冲、发布顺序和超时检查见[通信微测](../direct_sum/README.md)。只在此测试进程内替换符合条件的同步求和，使用发送进程白名单。不得将启动参数中的 `--sum-method native` 解释为此时全部规约仍在使用 HCCL。
- 在复用稀疏键的 30 个主干层，等到分页元数据齐备后再运行残差更新、mHC、QA/KV、QB、RoPE 和注意力。其余层继续产生稀疏键。草稿网络需要第 37、38、39 层入口的残差均值。融合后原读取点早于写入，在同一内核中从已舍入的残差生成均值，核对辅助输出和完整采样记录。

## 八路实测

下表取两次独立引擎启动，按种子 77–80 配对，每种输入长度各生成 256 token × 4。使用同机相同的模型元数据，分别通过构建和运行函数启动。对照使用位图 W1、交错预取、D84 和稀疏注意力，候选额外启用 `--ep-fast8 on`。均取 `prepare-t6 compare` 的 single 间隔，逐请求去掉首尾各三步后合并。正式计时未开 profiler。吞吐列用 4661 除以步时毫秒数，便于固定接受长度横向比较。

| 输入 | 间隔数 | 对照均值 / P95 ms | 候选均值 / P95 ms | 步时降幅 | 候选归一 tok/s |
|---|---:|---:|---:|---:|---:|
| 128 | 159 | 12.7009 / 13.2375 | 11.5391 / 12.0528 | 9.15% | 403.9 |
| 2048 | 161 | 13.9066 / 14.3870 | 12.7266 / 13.2146 | 8.49% | 366.2 |

8 对同种子请求全部缩短，单对差值为 1.152–1.193 ms。1 条 canary、8 条常规请求、28 条准备模式记录的输出摘要、计数和间隔数都匹配。各 rank 均覆盖主干 40 层和草稿 3 层，本轮无通信超时。单独的设备事件重放中，rank 0 主干图由 10.806 / 12.079 ms 降到 9.669 / 10.931 ms。该对照评估组合效果，不能直接分摊到某个算子，也未包含 W2 合并与通信的进一步融合。

## 使用方法

使用[预取实验](../ep_prefetch/README.md)的 0.35 镜像、元数据目录和八路顺序。先确保八个 DIE 空闲且获授权，支持同卡和交换互联。先跑通信微测和确定性规约顺序测试。遇映射、超时、数值或覆盖错误立即停止。编译只涉及候选库。所有结果使用新目录。

```bash
set -euo pipefail
flags=(--soc a3 --version 0.35 --offline --image "${IMG:?}" --model "${MODEL_DIR:?}"
       --devices "${DEVICES:?}" --weights dummy --profiles fast-qb-wo-tail-ep
       --kernel-cores 24 --hccl-mode deterministic --sum-method native --draft graph
       --tokens 256 --repeat 4 --lengths 128,2048 --seed 77 --temperature 1
       --memory 0.90 --context 8192 --prepare-t6 compare --prepare-cpu --prepare-events
       --diagnose --triton-cache --timeout 1800 --a3-ep-allgather
       --ep-prefetch stagger --ep-shared-d84 --ep-sparse6 --ep-bitmap on)
group=fast-qb-wo-tail-ep
./bench8.sh run "${flags[@]}" --output "${OUT:?}/control"
for mode in check on; do
    ./bench8.sh run "${flags[@]}" --ep-fast8 "$mode" --output "$OUT/$mode"
    PYTHONPATH=deploy/ascend python3 -B - "$OUT/control/$group" "$OUT/$mode/$group" <<'PY'
import sys
from pathlib import Path
from pair_outputs import compare
r = compare(*map(Path, sys.argv[1:]))
print(r)
if not r['greedy']['equal'] or not all(
        g['output_matches'] == g['counter_matches'] == g['rows'] for g in r['groups'].values()):
    raise SystemExit('Output or acceptance mismatch')
PY
done
```

`check` 同时执行参考和候选以检查逐位一致性，不计入加速比。只比较 `control` 和 `on` 的同模式结果。检查各组 `prepare.json` 的双长度 greedy、请求输出、计数与样本数，记录 single 的均值和 P95。当前逐算子报告依赖每步 43 个独立注意力标记，不能用于此融合路径。

## 复核边界

- 短测先用 `--tokens 128 --repeat 2`，两种输入长度共 21 条 canary、常规及准备模式记录。首版 `check` 在八路均通过，最后一条常规请求每路累计核对门控 6,320 次、融合注意力 4,740 次、分块规约 13,918 次，各项差异为零。KV 比对按页步长构造六行偏移，避免高级索引在捕图时物化整个分页缓存。
- 首版去掉参考计算后，一次独立启动在首个请求发生规约超时，该次启动无有效成绩。图内版本将每个标记的轮询次数上限从 60,000 改为 1,200,000，并在超时时记录分块、代次及对端逻辑 rank。标记就绪即结束等待。微测仍用原上限。上限按循环次数计，不能当作固定的时间。首轮超时根因待定位，任何超时仍使整次运行无效。
- `--ep-fast8` 使用图内进程间共享缓冲区。异常时请结束整个测试进程组后新建引擎，避免复用失败的通信状态。分块与位图仅验证上述固定并行形状。未验证多节点和其他设备拓扑。
