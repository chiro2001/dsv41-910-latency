# 910C 八路 EP8 主干路由与 W1

限定 vLLM-Ascend 0.35、A3、1214 W4A8 dummy、BS=1、DSpark K=5、TP8 + EP8、AllGather 策略、确定性原生规约。只替换捕图时 T6 的 40 层路由与局部上投影。预填充、T5、W2、共享专家流以及通信保持原实现。若模型有 hash 层或不能完整覆盖 40 层，本实验不会通过验收。

每个 token 的一个 Vector 核计算 sqrt-softplus、加对应偏置选取 Top6，再用未加偏置的分数归一化。根据设备上的 token ID 选择文本偏置或五个连续的图像标记对应的视觉偏置。另六个 Vector 核并行完成激活量化和有符号半字节拆分。每个 token 额外写一个 64 位整数，其中低 48 位标识当前 rank 拥有的专家。全局专家编号保持原值。

18 个 Cube 各负责 256 列。合并六行位图后，只遍历本地活跃专家。每三个 Cube 错开读取起点，完成最后一段 K 之前准备好下一位专家的首段权重。仍用原有 NZ 权重，不引入第二份权重副本。激活核产生后续 W2 所用的紧凑行号、尺度和标签。

## 复测

使用[八路预取实验](../ep_prefetch/README.md)的镜像和 flags，在仓库根目录运行。先确认八个设备均获准使用且空闲。各目录必须是新目录。每个命令结束后再执行下一个。

```bash
set -euo pipefail
ep=(--ep-prefetch stagger --ep-shared-d84 --ep-sparse6)
./bench8.sh run "${flags[@]}" "${ep[@]}" --output "${OUT:?}/base"
./bench8.sh run "${flags[@]}" "${ep[@]}" --ep-bitmap check --output "$OUT/check"
group=fast-qb-wo-tail-ep
python3 -B deploy/ascend/pair_outputs.py "$OUT/base/$group" "$OUT/check/$group"
./bench8.sh run "${flags[@]}" "${ep[@]}" --ep-bitmap on --output "$OUT/on"
python3 -B probes/engine8/ep_prefetch/compare.py "$OUT/base" "$OUT/on"
```

`check` 在图中同时执行两条路径，逐位核对 FP32 分数、专家 ID、消费者收到的 ID、索引、标签、有效行尺度和量化激活。其耗时包含参考实现与比较算子，不用于测速。检查 canary 和 requests 各 rank 的 `hooks.bitmap910`，要求 40 个路由器全部命中，生产和消费计数相等。只在所有请求输出摘要和接受计数相符时比较性能。离线工具只打印比较结果，返回成功表示已完成比对。精度验收仍需真实权重。

## 128 输出的短测

使用上述协议，输出改为 128 token，repeat 2，种子 77、78。每个长度合并两次请求的 single 间隔，计时不含 profiler。这里列出初版原型在同一台机器上的两次独立启动。打包入口保留了该原型使用的唯一 W1 模板。归一吞吐按每步 4.661 个输出 token 计算。

| 输入 | 稳态间隔 | 参考均值 / P95 ms | 位图均值 / P95 ms | 位图归一 tok/s | 主干设备事件 ms |
|---|---:|---:|---:|---:|---:|
| 128 | 33 | 12.9937 / 13.4173 | 12.6445 / 12.9925 | 368.6 | 11.1724 → 10.8327 |
| 2048 | 34 | 14.2363 / 14.9185 | 13.9794 / 14.5864 | 333.4 | 12.3624 → 12.0974 |

两个长度均为两个种子更快。1 条 canary、4 条常规请求和 16 条 prepare 记录的输出摘要及接受计数一致。主干事件来自另外的诊断请求。短测只能筛选方向，不能估计真实权重精度和长时间尾延迟。

打包后的 `check` 在相同短测上再次匹配 21/21 条输出与计数。每路捕图的生产和消费计数均为 120，命中 40 个不同的路由器。到第四条常规请求结束，每路累计核对 6,320 次，全部比较项为零。该计数不包括随后执行的 prepare 交叉测试。
