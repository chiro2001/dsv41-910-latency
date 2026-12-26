# 64 GiB 显存下怎样选择八路专家布局

结论是先测纯 TP8 分核并行，保留 EP8 实机基线，并用 EP2×TP4 检查均衡性与补零成本之间的取舍。这个分支提供算子、权重读取和存储探针。混合布局目前只用作局部实验，不会修改八卡启动配置。

八路指 8 个逻辑 rank。下面按一个 rank 对应一个 DIE 计。主干 40 层、每层 384 个专家，草稿 3 层、每层 128 个专家。每个专家的全宽为 2304，输入隐层宽度为 5120。设专家并行度为 E，每个专家切成 8/E 份。只改变 E 时每 rank 的 W4 基本矩阵总量相同。纯 TP8 每 rank 持有全部专家编号对应的 1/8 通道。EP8 每 rank 只持有本组的完整专家。

## 常驻容量

| 布局 | 主干 / 草稿每层本地专家数 | W2 逻辑 → 物理 K | 主体 W4 GiB | 尺度与偏置 GiB | 路由专家合计 GiB |
|---|---:|---:|---:|---:|---:|
| TP8 | 384 / 128 | 288 → 320 | 33.633 | 1.002 | 34.635 |
| EP2×TP4 | 192 / 64 | 576 | 32.432 | 0.552 | 32.983 |
| EP4×TP2 | 96 / 32 | 1152 | 32.432 | 0.327 | 32.758 |
| EP8 | 48 / 16 | 2304 | 32.432 | 0.214 | 32.646 |

W4 以 0.5 字节/参数计算。每个输出通道计 8 字节 scale 和 4 字节校正项，W2 在 TP 分片间各有一份。表中 TP8 按 GMM 要求 K 为 64 的倍数计算。仅 W2 额外补零 1.201 GiB。能直接使用 K=288 时可以扣除此项。还需另计注意力、共享专家、词表、Engram 驻留部分、KV、通信、图和加载峰值。仅凭表中数据无法证明完整引擎可装下。实机应同时记录设备内存、峰值 allocated / reserved 和模型加载日志。

## 路由与有效带宽

A3 的两个 DIE 各测 96 轮，连续读 5.662 GB，64 KiB 分块绕过 L2，单 DIE 中位有效读速率分别为 **1.52418 和 1.52350 TB/s**。每次读取的半字均参与逐列累加，计时后核对结果。两块 DIE 各自运行，不能将两者带宽相加后套给一个 rank。20 块和 24 块的下表实验都在物理 24 Cube、48 Vector 的 DIE 上完成。需在物理 20 Cube 的 A2 复测。

| 布局和访问策略 | L128 / L2048 每步路由矩阵 GB | 单独索引读取 ms | 24 块 W4A8 路由计算 ms | 20 块 W4A8 路由计算 ms |
|---|---:|---:|---:|---:|
| TP8 原槽位 | 3.406 / 3.406 | 3.238 / 3.235 | 3.243 / 3.246 | 3.348 / 3.353 |
| TP8 排序去重 | 3.214 / 3.216 | 3.776 / 3.779 | 未测 | 未测 |
| EP2×TP4 最忙组 | 3.493 / 3.515 | 3.742 / 3.754 | 3.585 / 3.645 | 3.643 / 3.697 |
| EP4×TP2 最忙组 | 4.134 / 4.170 | 3.843 / 3.879 | 3.956 / 4.023 | 3.981 / 4.044 |
| EP8 最忙组 | 5.235 / 5.287 | 4.643 / 4.695 | 4.719 / 4.847 | 4.709 / 4.837 |
| EP8 固定组 0 | 3.304 / 3.224 | 2.985 / 2.921 | 未测 | 未测 |

- [路由输入](../probes/w4a8/routes.npz)来自裁剪实验，T6 每层 36 个槽位，T5 每层 15 个槽位。主干和草稿按记录序号配对，记录未保证来自同一个真实 step。真实权重、请求内容、接受率和热点分布会改变结论。
- 最忙组按每层本地不同专家数最大选取，用路由槽位数打破平局。这个代理会在层之间切换组，不能代表某一固定 rank，也未计入同步。TP8 原槽位允许重复读取。EP 的去重字节数仅表示不同专家矩阵的体积，计算内核仍会处理每个被选中的槽位。
- 索引读取是 AIV 上独立运行的 86 次 32 KiB 分块读取，按 256 组记录取均值，再对两个 DIE 取平均。各次调用按核核对头尾各 16 个半字的列和。它包含索引与启动成本，和 Cube 权重流水不同。不能把这一列加到计算时间上，也不能把它作为所有 GMM 的下界。
- 路由计算使用 43 层独立 dummy 权重，每个长度 96 组，种子 6147。起点在 Top-K 之后，包含路由、量化、W1、限幅 SwiGLU、再量化、W2 和概率归并。每个组别和长度都与同布局 CANN 参考逐值比较 125,337,600 个 BF16 输出。未包含共享分支、注意力、通信和采样，不能折算成输出 TPS。
- 单独对访问顺序做 128 组交错试验，L128 原序完整读 3.038 ms，仅排序 3.554 ms，按首次出现顺序去重 2.909 ms，排序且去重 3.431 ms。先验证访问顺序带来的影响，再决定是否值得为约 6% 的重复字节增加热路径操作。
- 独立用种子 8391 对 EP2×TP4 做 128 组配对。24 块的 L128 / L2048 从 3.545 / 3.550 ms 到 3.387 / 3.408 ms，分别 120、111 组更快。20 块从 3.640 / 3.654 ms 到 3.454 / 3.474 ms，两个长度均为 128 组更快。两者均采用 W1 输出宽 128、K 分块 1024，W2 输出宽 1024、K 分块 192。保留原来的草稿配置。

## 迭代次序

1. 对纯 TP8 优先重叠共享 W8A8 和路由 W4A8。限制共享分支的分块数，记录同一构建下串行 / 并行的 step、P95 和实际重叠时间。共享分支与主流争用资源时，按完整周期选型。
2. 验证 EP2×TP4 和 EP8 时同时看最忙组与固定组。混合布局还需要验证加载分片、各组量化尺度、跨 rank 概率加权和归约，防止重复计算共享分支。
3. 在 8 个真实 rank 记录空载归约与前一算子的到达差。按同一组输入的输出、接受计数和最慢 rank 确定优先融合的边界。两路链路不能替代八路同步。

另计主要非路由矩阵约 2.283 GB/步。假设每种矩阵只从 HBM 读一次，TP8 原槽位在上述连续带宽下约 3.73 ms。估算不含 KV、量化工作区、尺度、同步和调度，缓存命中也会改变流量。这个数字仅用于排序优化方向。对 910B 应先实测本机带宽，再用下列脚本代入。

## 复核和复现

CPU 上使用 Python 和 NumPy。自定义速率只影响估算列。

```bash
python3 probes/bandwidth/verify.py
python3 probes/bandwidth/verify.py --tb-s 1.4
python3 probes/split_experts/verify.py
```

实测需要一块空闲 64 GiB DIE、已加载的 CANN 环境和匹配的 vLLM-Ascend 0.35。请在仓库根目录执行。设 `DIE` 选择已分配设备。读取和算子微测使用直接调用，和引擎的任务队列设置不同。

```bash
set -e
source env/base.sh
source moe/vendor.sh
export ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} TASK_QUEUE_ENABLE=0
export PYTHONPATH="$PWD:$PWD/runner:$PWD/probes/w4a8:${PYTHONPATH:-}"
bash probes/bandwidth/build.sh
python3 probes/bandwidth/bandwidth.py 96 14055
python3 probes/bandwidth/routed.py --trials 256 --seed 1226
python3 probes/bandwidth/routed.py --order --trials 128 --seed 1226
```

另一个 DIE 的归档种子分别为 47831 和 8831。以下微测沿用上述环境。每次只运行一个布局，控制加载峰值。设 `GRID=20` 可复测 20 块配置。

```bash
grid=${GRID:-24}
(
  cd probes/w4a8
  mkdir -p tpbuild
  bash nz8build.sh
  bash nz5build.sh
  bash nz_resident_build.sh
  bash core20build.sh
  for op in resident draft core20; do bash nz8worker.sh "$op"; done
)
for ep in 2 4 8; do bash probes/split_experts/build.sh "$ep" "$grid"; done
for ep in 1 2 4 8; do
  python3 probes/split_experts/probe.py --ep "$ep" --rank $((1%ep)) \
    --grid "$grid" --count 96 --seed 6147
done
TRACE_INPUTS="$PWD/probes/w4a8/routes.npz" bash probes/split_experts/screen.sh 2 "$grid" 3298
modes=(2,5,4,4,4 2,5,2,4,5 2,5,0,4,8 2,6,4,4,4)
if [[ $grid == 20 ]]; then modes=(2,5,4,4,4 2,5,2,4,4 2,5,0,4,4 2,6,4,4,4); fi
python3 probes/split_experts/probe.py --ep 2 --rank 1 --grid "$grid" \
  --count 128 --seed 8391 --compare "${modes[@]}"
```
