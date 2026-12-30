# 910C 八路 EP8 · T6 跨专家预取

在 vLLM-Ascend 0.35 openEuler 的 A3 dummy 测试中，保持 TP8、EP8、每路 48 个完整主干专家和确定性原生归约。默认仅改 T6 路由专家 W1 和 W2 的计算调度。另有可选的共享专家支路。草稿和未命中的形状继续使用原入口。均未对真实权重做精度评测。

| 方案 | W1 Cube × 列 | W2 Cube × 列 | 相邻六核组的专家起点 | K 分块 |
|---|---|---|---|---|
| 原版 | 24 × 128，跨组分配 | 24 × 512，跨组分配 | 默认 | 原调度 |
| split | 18 × 256 | 20 × 256 | 仅 W1 错开 | W1、W2 均轮换 |
| stagger | 18 × 256 | 20 × 256 | W1、W2 均错开 | 两者从首段依序读 |
| full | 24 × 192 | 20 × 256 | W1、W2 均错开 | 两者从首段依序读 |

每个参与的 Cube 固定负责一条输出列带。处理当前专家最后一段 K 时，在另一块 L1 缓冲中预取下一个专家的首段 NZ 权重。原有的 B 就绪事件同时覆盖此前的激活搬运。提前读 B 后，这个先后关系消失，需要额外的 MTE2→MTE1 事件保护当前激活。遗漏这个等待会出现随机的整块 FP16 差异。两条支路的 scale、输出布局、路由映射与 BF16 合并顺序均保留。

## 单设备数值和耗时检查

先按项目设置加载 CANN 环境，指定一个获准且空闲的逻辑设备，确保 PyTorch 只看见一个设备。在仓库根目录执行以下命令。参考库和两个候选库各自输出到独立位置。

```bash
set -euo pipefail
p=probes/engine8/ep_prefetch
bash probes/w4a8/ep8build.sh 24
for plan in split full; do
    bash "$p/build.sh" "$p/build/$plan" "$plan"
done
TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 python3 -B "$p/check.py" \
    probes/w4a8/libep8.so "$p/build/split/libep8_cross.so" "$p/build/full/libep8_cross.so"
```

W1、W2 分别做 42 组 FP16 位级对照，覆盖无命中、1–36 个专家、重复命中及超过八行的合成压力场景。未写入的行应保留哨兵。独立图计时使用 24 组不同专家编号，每次计时重放 3 次，按单次调用折算。这里只测原始投影。八路引擎另在捕图前对每层进行全命中、混合、空路由的 CANN 对照。

## 八路复测

使用[八路指南](../../../docs/agent-bench8.md)中已组装的 A3 镜像。可用同一镜像分别运行下列对照和候选。需要设置 `IMG`、`MODEL_DIR`、`DEVICES` 和一个全新输出目录 `OUT`。相同的启动参数也可先用 `plan` 检查。

```bash
set -euo pipefail
flags=(--soc a3 --version 0.35 --offline --image "${IMG:?}" --model "${MODEL_DIR:?}"
       --devices "${DEVICES:?}" --weights dummy --profiles fast-qb-wo-tail-ep
       --kernel-cores 24 --hccl-mode deterministic --sum-method native --draft graph
       --tokens 256 --repeat 4 --lengths 128,2048 --seed 77 --temperature 1
       --memory 0.90 --context 8192 --prepare-t6 compare --prepare-cpu --prepare-events
       --diagnose --triton-cache --timeout 1800 --a3-ep-allgather)
./bench8.sh run "${flags[@]}" --output "${OUT:?}/ref"
./bench8.sh run "${flags[@]}" --ep-prefetch full --output "$OUT/full"
./bench8.sh run "${flags[@]}" --ep-prefetch split --ep-shared-d84 --output "$OUT/split-shared"
python3 -B probes/engine8/ep_prefetch/compare.py "$OUT/ref" "$OUT/split-shared"
```

复核脚本只读已有文件，要求上述两种长度、4 个种子、相同镜像、相同准备代码、相同设备顺序和工作负载。它允许启动器修订与预取选项变化，请另行核对修订内容。脚本核对八路 40+3 层覆盖、贪心、输出摘要、计数和步数。差异会中断比较。

可将 `full` 改成 `split` 并更换输出目录。选项只对 A3 八路 dummy 的上述 AllGather 配置生效。候选由同一组装镜像在无网络、未分配设备的容器内单独编译，超时为 180 秒。程序将库只读挂到候选引擎，并把方案、脚本与二进制散列记录到 `plan.json`。预检和默认镜像不变。

`--ep-shared-d84` 仅搭配 `split` 或 `stagger`。T6 共享上投影沿用模式 17（6 Cube），下投影使用[常驻激活的模式 4](../shared_down/README.md)（2 Cube）。原共享流的事件和相加位置不变。主干 W1 和共享上投影合计 24 块，W2 和共享下投影合计 22 块。这是启动网格大小，不能保证硬件以固定核号分配这两条流。触发前逐层核对上投影、激活、缩放和下投影，T5 保持原样。

## 首轮观测

基础镜像 v0.35.0rc1-a3-openeuler，组装代码 `cad0c8d`。引擎测量时仅将候选动态库与启动标识只读挂载，后续入口生成的 full 动态库散列也已核对。下表是每种长度 4 个种子、256 输出、BS=1、DSpark K=5 的 `single`，在 `prepare.json` 的 `lengths` 下读取。独立事件及 profiler 数据不计入均值。归一吞吐按 4661 除以步时毫秒数计算。

| 版本 | L128 均值 / P95 ms | L2048 均值 / P95 ms | 归一 tok/s 128 / 2048 |
|---|---|---|---|
| 原版 | 13.8619 / 14.4535 | 15.1596 / 15.7437 | 336.2 / 307.5 |
| split | 13.5782 / 14.1458 | 14.9074 / 15.4411 | 343.3 / 312.7 |
| full | 13.5548 / 14.1122 | 14.8189 / 15.3189 | 343.9 / 314.5 |
| split + 共享 D84 | 13.2843 / 13.7998 | 14.6105 / 15.1504 | 350.9 / 319.0 |

表中三种候选相对原版分别 8/8 个种子与长度配对变快。每次跨进程比较 1 条 canary、8 条普通计时、4 条输入检查与 24 条交错计时的输出摘要、计数和计时步数，37 条一致。仅把共享支路改成原有的 6/5 块而保持路由支路不动时，实测回退到 14.6421 / 16.0145 ms。不能把组合收益单独归于预取或减少用核。引擎退出时各组有 worker 回收告警。机器、路由与硬件拓扑会影响结果，单次进程间差值未剔除机器状态变化。仅限本次合成负载。
