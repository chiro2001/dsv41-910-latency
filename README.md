# DeepSeek V4.1 Flash on Ascend 910 A3

**W4A8 低时延推理实验** · [MITNC-1.1](LICENSE) · [算子清单与 SuperKernel](docs/kernels-910.md) · [八卡验证计划](docs/tp8-plan.md) · [计时方法](docs/measurement.md)

本项目研究如何降低昇腾 910 A3 上 DeepSeek V4.1 Flash 的单请求解码时延。目标配置为八卡 TP8、BS=1、DSpark K=5。仓库包含 Ascend C 算子、vLLM-Ascend worker 插件、路由回放和可离线复核的测量数据。

**当前进度**　TP2 已跑通裁剪模型的引擎测试。TP8 已验证单个 rank 的本地计算。真实八卡、完整权重和服务吞吐仍待测。

| 实验范围 | 度量结果 | 如何解读 |
|---|---:|---|
| [A3 TP2 引擎](docs/engine.md)，128 输入，1280 输出 | **40.103 → 26.568 ms/step** | 同配置减少 33.75%，实测 decode 116.33 → 175.47 token/s。采用 dummy 权重与合成接受判定 |
| [TP8 单分片](docs/tp8-output.md)，40 层主干与 3 层草稿 | **8.927 → 8.712 ms** | Wo_B 预排布，P95 为 8.758 ms。逐层独立 dummy 专家权重，无通信及完整采样 |
| [TP8 尺寸、两 rank 归约](docs/yuan-fastpath.md) | **16.332 → 12.842 ms** | 主干循环使用 4 组专家权重，86 次两路 HCCL 归约。与上一行的权重复用、路由均不同 |

[逆 RoPE 与 C2 投影](docs/tp8-rotation.md)的同轮均值从 9.244 降到 8.854 ms。[连续前缀注意力与专家归并](docs/tp8-short.md)的同轮均值从 10.067 降到 9.237 ms。[压缩 KV 写回](docs/tp8-compressed.md)的同轮均值从 10.207 降到 9.988 ms。[下投影预排权重](docs/tp8-down.md)的同轮均值从 10.321 降到 10.228 ms。[上投影片上复用](docs/tp8-resident.md)的同轮均值从 10.497 降到 10.418 ms。[门控复用](docs/tp8-gate.md)的同轮均值从 10.663 降到 10.484 ms。[Q_B 投影与部分旋转融合](docs/tp8-query.md)的同轮均值从 11.028 降到 10.600 ms。[按 Top-K 顺序执行专家](docs/tp8-flat.md)的三轮对照中，保留排序的 144 列 W1 基线为 11.398 ms，门控融合与提前共享专家组合为 11.092 ms，P95 为 11.289 ms。此前 [PTO S4 与双 INT4 打包测试](docs/pto-s4.md)中，同轮 192 列基线为 11.632 ms，144 列原生版为 11.219 ms，PTO 版为 11.195 ms。

此前阶段记录包括 [INT4 权重排布、输出融合与 EP 对照](docs/tp8-fusion.md)、[PTODSL 和原生 Ascend C 混合编译](docs/pto-mix.md) 和 [576 列投影](docs/tp8-projection.md)。同轮 slot12 为 12.134 ms，缩窄上投影平均节省 0.334 ms。两次实验反转候选的捕获顺序，192 列版各捕获两份图，384 次单次回放的 P95 为 11.911 ms。独立的[混合 QKV 复测](docs/pto-mix.md)中，重编 Ascend C 为 11.842 ms，PTODSL 混合版为 11.921 ms，未看到稳定加速。

每轮 4.661 token 是 TP2 引擎对照中给定的合成期望。单分片和两 rank 回放不产出 token，不用于换算八卡 TPS。全部引擎请求都用程序生成的输入，测试不涉及线上用户请求。

## A2 / A3 单机八路真实权重测试

已准备好完整 1017 或 1214 W4A8 权重、重组 Engram 且有权使用 8 个逻辑设备时，可直接运行下列命令。详见[内网 Agent 操作指南](docs/agent-bench8.md)。

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend ./bench8.sh
```

脚本自动识别 A2 / A3，分别选用 vLLM-Ascend 0.35 的 openEuler 镜像 `v0.35.0rc1-openeuler` / `v0.35.0rc1-a3-openeuler`。内网已预载镜像时加 `--offline`，自定义基础镜像用 `--base-image`。默认构建后执行 HCCL 预检及 TP8 原生和优化两组。加 `--profiles native,fast,native-ep,fast-ep` 可同时测试 TP8+EP8。用 `--profiles native,fast,fast-qb` 单独验证 Q_B 融合的增益。原生与优化路径都使用真实接受判定。脚本仅启用已接入的 KV、slot、QKV 与 mHC 优化，单分片实验结果另列。

## 快速复核

有 Python 3.12 和 NumPy 即可离线重算表中的指标，无需 NPU 或模型文件。

```bash
git clone https://github.com/chiro2001/dsv41-910-latency.git
cd dsv41-910-latency
python3 -m pip install numpy
bash bench/verify_public.sh
```

这组检查会比较 5 对引擎记录中的 token ID，重算 TP8 分片和 EP8 回放统计，并从设备相对时间线还原耗时分布。生成步骤在 [A3 复跑说明](docs/reproduce.md)。

## 从哪里开始读

| 模块 | 源码与实验 |
|---|---|
| W4A8 路由专家 | [INT4 Cube 流水](moe/a3_stream.asc)、[激活、再量化与合并](moe/a3_vector.asc)、[与 CANN 的对照](docs/w4a8-ep8.md) |
| mHC 与投影融合 | [mHC](mhc/exact/fast/kernel.asc)、[门控融合](probes/w4a8/gate.asc)、[跨层边界](probes/w4a8/join.py) |
| Attention | [QKV](qkv/packed.asc)、[SMLA 与索引](attention/attention910.py)、[TP8 Wo_A](probes/w4a8/wogen.py) |
| 调度与回放 | [vLLM 插件](runner/)、[43 层图](probes/w4a8/faststack.py)、[独立权重对照](probes/w4a8/rank_probe.py)、[43 层融合实验](probes/w4a8/p0rank.py)、[EP8](docs/ep8-screen.md) |
| 架构参考 | [950DT 的时延来源](docs/why-4ms.md)、[Track F 移植分析](docs/yuan-superkernel-910.md)、[PyPTO 对照](docs/pypto-910.md) |

## 参考与许可

本项目参考 [linfeng-yuan 的 vLLM-Ascend 分支](https://github.com/linfeng-yuan/vllm-ascend/tree/feat/dsv41-low-latency-tp8) 和 [Ascend DSV4.1 Kernels](https://github.com/linfeng-yuan/ascend-dsv41-kernels)。A3 实验采用整数 W4A8 路由专家。950DT 的 MXFP4 与多层 Track F 数据只用于架构比较。

自研代码和本项目的实验文档采用 [MIT + No Capture License 1.1](LICENSE)，属于源码可用许可，含适用范围限制。许可模板来自 [the-shop/mitnc](https://github.com/the-shop/mitnc/tree/v1.1)。vLLM、vLLM-Ascend、CANN、模型、分词器和其他外部依赖分别适用其原有条款。本仓库不分发这些依赖或模型参数。
