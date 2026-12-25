# DeepSeek V4.1 Flash 的 A3 mHC 融合核

适用环境为 Ascend910_9382、CANN 9.3.0.P253、torch_npu 2.13 开发版、vllm-ascend 0.35.0rc1。已验证单请求 T=6 的 target 和 T=5 的 DSpark。核固定 H=5120、hc_mult=4，使用 20 个 Cube 核和 40 个向量核。上层适配器要求 20 次 Sinkhorn 迭代，保留检查点的 norm_eps 和 hc_eps。

## 实测

本组仅启用 `mhc.adapter`。模型为 `models/e16`，16 个路由专家、W4A8、dummy 权重、TP1，启用 FULL_DECODE_ONLY 和 DSpark greedy。输入 128，输出 256，预热 64，seed 77，合成接受长度 4.661。两次各取 49 个稳态 step，两次都接受了 275 个 draft token 中的 200 个。

| 单项 | 原生 | 混合核 |
|---|---:|---:|
| T=6 单边界中位数 | 45.364 µs | 19.123 µs |
| T=5 单边界中位数 | 43.980 µs | 18.779 µs |
| step 均值 | 39.146 ms | 36.755 ms |
| step 中位数 | 39.089 ms | 36.870 ms |
| step P95 | 39.891 ms | 37.462 ms |
| 实际端到端输出速率 | 112.13 token/s | 118.89 token/s |
| 按 4.661 和均值换算 | 119.07 token/s | 126.81 token/s |

单边界计时在图内连续展开 120 次，用 NPU Event 记录 5 批、每批 14 次回放的中位数。该微测复用相同权重，不能把差值直接乘以层数推算端到端。端到端平均 step 减少 2.391 ms，降幅 6.11%。以上为单轮时延结果。合成接受率和 dummy 权重不能验证真实模型质量。

单边界、图回放和尾部对照合计 56 项通过。另测 T=5 和 6 各 5 组换输入回放，覆盖随机、对角占优、首层、全零和 1e-10 量级。固定每个边界的随机分支输出，仅让四路残差和 pre/post/comb 持续传递，得到以下最差值。

| 输入 | 对原生，单边界最大 pre / post / comb 绝对误差 | 多边界后 y 最低余弦相似度 | y 最大相对 L2 |
|---|---|---:|---:|
| T=6，80 次 | 4.47e-8 / 1.19e-7 / 1.19e-7 | 0.99999828 | 0.001857 |
| T=5，6 次 | 4.47e-8 / 5.96e-8 / 1.19e-7 | 1.00000000（按显示精度） | 0.0000546 |

全链路与原生的前 26 个输出 token 相同，256 个位置中共有 39 个相同。归约和舍入带来的偏差可能在后续量化、路由和采样中放大。不能把这组运行称为逐位等价。`result.json` 保留两次测试的参数、各项结果和构建文件 SHA-256。`summarize.py` 从远端同目录的 `same_native.jsonl`、`same_mixed.jsonl`、`final_graph.log`、`exact_accuracy.log` 重建摘要。

## 调用方式

在已分配 A3 设备且已加载项目环境的工作进程中执行。单独运行算子时，要在第一次初始化 NPU 前调用 `bootstrap_custom_op_env()`，保证 HcPost 和 HcPre 的 tiling 已注册。

```bash
# 从仓库根目录执行
source env/base.sh
cd mhc
bash build.sh
python3 -B bench.py --device 0 --strict --unroll 120 --iters 14 --batches 5
python3 -B accuracy.py --device 0
```

`--device 0` 指进程可见的逻辑设备。请按已分配的卡设置进程可见范围。仅需 CPU 对照时可执行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -B bench.py`。运行引擎时在现有命令前设置 `LX_PATCH=mhc.adapter`，由 `init_worker_extension()` 调用 `install()`。补丁只影响当前进程。新进程不设置此选项即可回到原生。

```bash
# 从仓库根目录执行
LX_PATCH=mhc.adapter DIES="${ASCEND_RT_VISIBLE_DEVICES:?}" bash runner/run.sh \
    --compile '{"mode":0}' --method greedy --out 256 --warmup 64 --repeat 1 \
    --trace mhc/recheck-$(date +%s).jsonl
```

直接使用 `from mhc import mhc910 as m`。先调用 `m.initialize()`，然后在 `torch.inference_mode()` 下调用下列函数。

- `m.make_dummy_weights(device, seed)` 返回 `(projection, scale, base, gamma)`，对应 FP32 的 [24,20480]、[3]、[24] 和 BF16 的 [5120]。这些随机权重只用于独立算子测试。
- `m.boot(embeddings, *weights)` 使用四份 embedding 和 [1,0,0,0] 初始混合系数，返回 `(residual, y, post, comb, pre)`。
- `m.mega_mhc(x, residual, pre, post, comb, *weights)` 采用同一输出顺序。新残差由旧 post、comb 和分支输出 x 计算，折叠使用输入 pre，返回的 pre 传给下一边界。
- `m.tail(x, residual, pre, post, comb, gamma)` 返回 `(residual, output)`。DSpark 的末尾不使用 gamma。

## 实现和边界

`adapter.py` 接入 `_forward_ffn` 和 `_try_fuse_attention_input`。保留第一层、Engram 更新前、最后一层输出和分段边界的原始入口，保留辅助头读取的四路 BF16 残差。注意力投影仍使用原始的 W4A8 分支，避免把 INT8 输入交给 950 的 MXFP8 接口。引擎启用的是 `csrc/mhc910.asc` 的单次混合核启动。

1. 向量核计算 HC-post 并保留 BF16 舍入，使用旧 pre 折叠且再次舍入到 BF16。Cube 在此期间预取投影权重。
2. 向量核对折叠后的值执行 RMSNorm。Cube 分 20 个 K=1024 的区间计算投影，每个区间执行两次 K=512 的矩阵乘。将 X 补入 24 列投影余下的槽位，取 X 与自身内积的对角元得到平方和。
3. 依照原生 K 分片次序相加，分别生成下一组 pre、post 和 comb。comb 使用行 softmax 和 20 轮带原始 epsilon 的 Sinkhorn。

`split_mhc` 和 `Overlap` 是分流对照，默认引擎不启用。`diagnostic.py`、`sweep.py`、`overlap.py` 用于分别检查投影精度、迭代开销、投影交接。测试过的 K=32 实验分支未通过数值检查，交付版本没有采用该分支。
