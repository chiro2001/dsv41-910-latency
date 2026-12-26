# 910C 同芯片双 DIE 的归约与 mHC 融合

这条实验分支回答一个问题。把每层需要的通信交给消费结果的计算核，完整引擎能省多少时间？

## 适用范围

- 只在 Ascend910_9382 同一颗芯片上运行两个进程，分别使用一个 DIE。要求 `aclrtGetDevicesTopo` 报告 SIO 互联。使用 vLLM-Ascend 0.35、CANN 9.3 系列。两路 HCCL AIV 为对照组。
- 使用 1214 裁剪元数据，主干 40 层、草稿 3 层，独立 dummy 权重。保留 TP8 的本地矩阵尺寸和 EP8 的 48/16 个本地专家。两路实际数据仍缺少另外六个 rank。请求为 BS=1、DSpark K=5、原生拒绝采样、主干 T6、草稿 T5。选用 20 块专家方案，物理设备仍有 24 个 Cube。
- 只对 `probes/engine8/run.py --sio-boundary` 生效。八卡 `bench8.sh` 沿用原有通信。不要将两路延迟换算成真实八卡速度，也不要把 SIO 通信代码用于其他拓扑。

## 双 DIE 裁剪引擎实测

| 输入长度 | HCCL 均值 / P95 ms | SIO 融合均值 / P95 ms | 均值变化 | 固定每轮 4.661 个 token，HCCL → SIO tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 11.473 / 12.725 | 10.788 / 12.040 | −5.97% | 406.3 → 432.1 |
| 2048 | 12.593 / 13.497 | 11.892 / 12.870 | −5.57% | 370.1 → 391.9 |

[对照组](../probes/engine8/sio/results/off)和[融合组](../probes/engine8/sio/results/on)是两次独立的引擎启动。统计 rank 0 相邻稳态 T6K5 入口间隔，按请求各去掉首尾三步，再按输入长度合并，共 252 和 251 个样本。两个进程的所有有效发送和接收进度一致。两次启动的预热和六次计时请求合计 7 个输出摘要、6 组拒绝采样计数均匹配。折算速度采用 4661 除以平均毫秒数，与真实请求的采样接受长度无关。

独立的逐核采集每个输入长度有 11 个稳态窗口。每步独立 HCCL AllReduce 由 88 次降为 6 次。其余 82 次的通信与求和由两个融合核承担。短输入每步的设备记录由 1156 条降到 1074 条，长输入由 1247 条降到 1165 条，两组都含 172 条共享专家辅助流记录。复核脚本去掉独立归约，按功能匹配两类融合核，检查其余主流操作顺序是否相同。

## 算法及校验

借鉴 [Yuan 分组核中计算与通信交接](https://github.com/linfeng-yuan/ascend-dsv41-kernels/blob/208b2fce96e35efc4bd0bccdf56547b6b6b9607a/src/dsv41_kernels/fused_layer/group_compose.py#L565-L654) 的顺序，保留 910 的 W4A8、BF16 残差和现有层间边界。逐层计算仍由图调度。这里验证了两个位置，尚未把多层放进同一个设备循环。

| 发送结果 | 接收结果的融合核 | T6 次数 | T5 次数 |
|---|---|---:|---:|
| 本地 Wo_B | 归约、mHC、归一化、FFN 门控 | 40 | 3 |
| 本地路由与共享专家之和 | 归约、mHC、归一化、量化、下一层 Q_A/KV | 37 | 2 |

[生成器](../probes/engine8/sio/generate.py)复用现有 mHC 的 post、collapse、投影顺序和所有中间舍入。每个 Vector 核推送 1024 个 BF16 值到另一个 DIE，发送进度标记，读取本地残差和系数。收到对端数据后，执行两路 FP32 加法并舍入为 BF16，然后继续 mHC。Cube 同时读取本层门控或下一层 Q_A/KV。两个嵌入归约、两个 Engram 前的 FFN 归约和两段末尾的 FFN 归约仍用 HCCL。

[探针](../probes/engine8/sio910.py)为 82 个位置分配独立收件区。进程间通过本地 CPU 通信组交换临时标识，使用 CANN 的 PID 白名单。运行前检查参与进程、设备及链路。捕图时检查 Wo_B 的归属、MoE 输出地址及下一层消费者。轮询有上限，超时会留下负的进度值，最后检查收发进度、实际参与的全部向量核以及两个 rank 的轮次。超时或进程异常的整次结果必须丢弃。仅在两边导入映射都关闭后，才关闭导出并释放缓冲区。

## 复跑

按 [裁剪引擎](shard-engine.md#复跑与复核)准备工作目录和 1214 元数据。只在已分配的同芯片双 DIE 上运行，确认 `DIES` 的两个设备 ID。以下命令在仓库根目录执行。两个进程之外不要并发使用这两个 DIE。

```bash
source env/base.sh
source moe/vendor.sh
(cd conf/1214 && sha256sum -c ../../env/1214.sha256)
python3 runner/reduce.py --source conf/1214 --output models/e384 --experts 384 --draft-experts 128
bash deploy/ascend/inside.sh build 1 0 0 1 1 1 1 0 1 1
bash probes/engine8/sio/build.sh
export DIES=0,1 TRACE_RANK0=1 TRACE_LONG=1
args=(--profile fast-qb-wo-overlap-ep --reject --kernel-cores 20 --hccl-mode aiv)
bash probes/engine8/replay.sh "${args[@]}"
bash probes/engine8/replay.sh "${args[@]}" --sio-boundary
```

取两次启动打印的 Output 目录分别作为 `OFF` 和 `ON`。复核本次运行用 `python3 probes/engine8/verify_sio.py --off "$OFF" --on "$ON"`。直接执行 `python3 probes/engine8/verify_sio.py` 会检查分支内的归档，复核不需要 NPU。每个输入长度有三个种子，各生成 512 token。逐核采集在计时完成后使用单独请求，CSV 仅含相对时间、算子名和网格。

## 八卡仍需验证

八路需要处理七个对端的发送、不同的互联、归约顺序和最慢的分片，还要决定如何在 20/40 和 24/48 的 Cube 与 Vector 资源上调度。两路结果不能证明八路 BF16 累加与 HCCL 逐值一致。真实权重下仍需八卡各 rank 的输出校验、拒绝采样计数和整步时延。当前分支没有为八卡增加启用入口。
