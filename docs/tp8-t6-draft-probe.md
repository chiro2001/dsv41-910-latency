# TP8 主干 W1 与草稿采样

本页记录 Ascend910_9382 单分片和双分片的 vLLM-Ascend 0.35 实验。使用 1214 W4A8 配置、TP8 EP1 的独立 dummy 权重、W2 K=320、BS=1、DSpark K=5，保留真实拒绝采样和 Engram 主机卸载。两项实验开关均默认关闭，后续[八卡可选组](tp8-reuse.md)同时包含这两项。

## 测量范围

以 [fast-qb-wo-add-dq](shard-engine.md#逆旋转和共享专家加法融合) 为基线。每个长度运行 3 个请求，种子 77 到 79，温度 1，输出 512 个 token。均值与 P95 取 rank 0 的相邻 T6K5 引擎入口间隔，去掉每次请求首尾各三步。以下每行的 7 个输出摘要和 6 组拒绝采样计数都与相同物理分片数的原生路径对齐。该检查只覆盖 dummy 输入下的重复性。

| 物理分片 | 变化 | L=128 均值 / P95，ms | L=2048 均值 / P95，ms |
|---:|---|---:|---:|
| 1 | [基线 A](../probes/engine8/t6probe/baseNew1.jsonl) | 11.468 / 12.367 | 13.158 / 13.319 |
| 1 | [仅 W1 A](../probes/engine8/t6probe/res1.jsonl) | 11.185 / 11.997 | 12.667 / 12.808 |
| 1 | [基线 B](../probes/engine8/t6probe/baseNew2.jsonl) | 11.433 / 12.358 | 13.121 / 13.282 |
| 1 | [仅 W1 B](../probes/engine8/t6probe/res2.jsonl) | 11.193 / 12.016 | 12.617 / 12.776 |
| 1 | [仅草稿偏置](../probes/engine8/t6probe/mbias1.jsonl) | 11.366 / 12.298 | 13.063 / 13.229 |
| 2 | [同轮基线](../probes/engine8/t6probe/base2r.jsonl) | 12.549 / 13.378 | 14.136 / 14.321 |
| 2 | [最初组合](../probes/engine8/t6probe/mix2r.jsonl) | 12.265 / 13.051 | 13.651 / 13.833 |
| 2 | [独立编译的组合](../probes/engine8/t6probe/mix2x.jsonl) | 12.276 / 13.074 | 13.650 / 13.826 |

最初组合、单项与基线由不同进程加载。早期试验使用独立替换库及本地补丁，配置记录里沿用基线组名。需要按表格和文件名区分。单分片只包含本地计算，双分片保留 88 次真实两路归约。两路的 HCCL、路由、权重读取及接受长度均不能替代八卡实测。

独立编译的组合记录两个开关以及每个 rank 捕获的草稿步骤。对比同轮基线，两个长度分别减少 0.273 和 0.486 ms。以每步 4.661 token 折算为 379.7 / 341.5 tok/s。按 [L128](../probes/engine8/t6probe/mix2xkernels.csv) 与 [L2048](../probes/engine8/t6probe/mix2xLkernels.csv) 独立轨迹，每步 W1 运行 40 次，草稿两种内核各运行 5 次。相对[早期基线轨迹](shard-engine.md#逆旋转和共享专家加法融合)，两档每步各少 25 条设备记录，草稿采样阶段从 0.419 / 0.406 降到 0.345 / 0.332 ms。该阶段包含启动之间的间隔。

## 两项改动

- [主干 W1](tp8-nz-resident.md)用独立的 `nz8_resident_op.so` 加载模式 12。逐层数值校验、原始 NZ 权重、主干 Top6、T5 Top3 与 W2 路径保持不变。两轮 43 层配对实测平均节省 37.3 µs。完整引擎另有 mHC、共享专家和同步耗时变化，不能把全部差值归给 W1。
- [草稿采样](../runner/bias910.py)在已安装版本的两个 Triton 内核中读取偏置。复用原有随机数、缓存和区间选择，按 logits 原始类型保留相加后的舍入，将采样位置减一移入内核。仅对单行 129280 维词表生效。遇到不同内核签名直接报错，非目标输入保留原始调用。采样探针同时检查原版、仅 1K 前缀扫描、再融入偏置三个实现。

[逐值对照](../probes/engine8/t6probe/biascheck.jsonl)包含五种数据类型与缓存布局，各 12 次 eager 和 96 次图回放，覆盖五列缓存、越界行掩码、不同温度、相同 logits、极值与部分负无穷。每次检查采样结果和整块缓存。单行 BF16 logits、BF16 缓存及 int64 位置下，五步图回放中位数由 135.77 降至 80.23 µs。计时对比已启用 1K 扫描的路径，不能将这部分再次加到引擎收益中。

## 复跑

按[分片引擎准备](shard-engine.md#复跑与复核)完成依赖、模型裁剪和八组扩展构建。以下命令在仓库根目录运行，按实际分配设置设备。独立进程分别运行，避免同名自定义算子重复注册。

```bash
source env/base.sh
source moe/vendor.sh
bash probes/w4a8/nz_resident_build.sh
bash probes/w4a8/nz8worker.sh resident
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=1 PYTHONPATH="$PWD/runner:${PYTHONPATH:-}" \
  python3 probes/engine8/check_bias.py
export DIES=0,1
bash probes/engine8/replay.sh --profile fast-qb-wo-add-dq --reject
TRACE_RANK0=1 TRACE_LONG=1 bash probes/engine8/replay.sh --profile fast-qb-wo-add-dq \
  --reject --resident-w1 --draft-bias
python3 probes/engine8/verify_t6probe.py
```

最后一行只检查已归档的 JSONL 和设备轨迹。独立撤掉任一开关即可测另一项。每轮新增的结果放在各自 `test.XXXXXX` 目录。
