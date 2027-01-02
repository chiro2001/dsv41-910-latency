# A3 解码 mHC 的逐位对照

单会话静态版针对 DeepSeek V4.1 Flash 的 BF16 解码，T 为 5 或 6，H 为 5120，mHC 为 4 路，20 轮 Sinkhorn。这里的适配器对其他形状仍走原生路径。双会话的 10 行和 12 行实现见[独立构建和逐位复核](dual/README.md)。

## 已验证用法和实测

在项目根目录运行时通过 `LX_PATCH=mhc.exact.adapter` 选择已验证的 204 模式。另一种独立实现用 `LX_PATCH=mhc.exact.fast.adapter`，它在处理残差时提前取入 gamma，并在 Cube 投影期间预先准备系数计算所需参数。两个插件共享操作符名称，每个进程只选一个。两者都依赖上级 `mhc/` 的基础适配器和库。

在已分配的 A3 设备上，使用相同的 `runner/run.sh`、16 个路由专家、单路 TP、dummy 权重、W4A8、DSpark 合成接受率 4.661、greedy、seed 77、128 token 输入、64 token 预热、256 token 输出。V2 目标模型启用 ACL graph。每项记录一次 run 0 中的 49 个 decode 步。

| DIE1 上的路径 | 平均步时 ms | P95 ms | 端到端 token/s | 与原生相同的 token |
|---|---:|---:|---:|---:|
| 原生 | 39.5597 | 40.3146 | 110.774 | 256/256 |
| 204 | 37.1419 | 37.8826 | 117.810 | 256/256 |
| 静态 204 | 36.9213 | 37.6813 | 118.214 | 256/256 |

平均步时分别降低 6.11% 和 6.67%。0.22 ms 的两版差值尚缺少重复运行，不能据此断言静态版稳定领先。各次预热检查均为有限值，采样统计相同。引擎在写完结果和 `finished` 后报告了残存进程清理提示，命令均以 0 退出。该组数值只覆盖当前削减模型和合成接受率，完整模型及真实采样性能仍需独立验证。

每版又在 T=6 和 T=5 上各检查 64 种输入、带中间输出的诊断图和实际图，包括全零、小数值、首次边界及尖峰分布。残差、归一化前后隐藏向量、rstd、pre、post 和 comb 的位表示都匹配。T=6 连续 80 次、T=5 连续 6 次传递残差及系数也都逐位相同。固定每次输入的外部分支输出，单独检查 mHC 误差累积。

- `result204.json` 和 `result_fast204.json` 保存同 DIE 对照、逐项检查、实卡图重放及源码与二进制摘要。
- `device_screen.txt` 保留初筛数据。`cpu_checks.txt` 保留离线指令仿真。**不要将其他实验模式用于引擎**。尤其是分离 NZ 缓存的 1 和 9 虽通过单核仿真，在实卡的三组混合系数上有明显偏差。向量平方根的若干模式也无法逐位复现原生 rstd。
- 完整的引擎追踪文件在远端本目录，`native1.jsonl` 为原生基线，另两份为 `exact204.jsonl`、`fast204.jsonl`。

## 原生顺序与改动

- 保留 `HcPost` 的四路累加顺序和第一次 BF16 舍入。用传入的 `pre_mix` 对新残差做一次乘法和三次融合乘加，并在 RMSNorm 之前再次舍入到 BF16。
- 在 20 个 Cube 核上沿 K 轴分片，每片 1024。投影 `X @ W.T` 用 HF32，平方和由单独的 FP32 `X @ X.T` 对角线给出。在 CPU 指令仿真中，即便 X 本身从 BF16 扩展而来，合并两者为同一次 HF32 矩阵乘法仍会改变平方和。
- 向量核按照分片 0 至 19 的顺序逐项累加。压紧存储的版本把每行 24 个投影值和 8 列平方矩阵存在同一行，向量核只须一次跨片读操作。
- RMSNorm 先把最后 1024 项加回前 1024 项，再将 4096 项依次对半相加至 64 项，最后做一次 `WholeReduceSum`。保留标量平方根和向量平方根两种版本，以 `npu_rms_norm` 返回的 `rstd` 和 BF16 y 共同判定。
- 只在调用进程内安装适配。沿用旧版对 Engram、首尾层和辅助输入的处理，`uninstall()` 可恢复。

## 构建

先在授权容器中加载项目和 CANN 环境，切换到 `mhc/exact`。默认的 HC 头文件来自 vLLM-Ascend 0.35.0rc1，RMSNorm 头文件来自 CANN 9.3.0.P253。其他目录可用 `HC` 和 `RMS` 环境变量指定。构建时通过 `prepare.py` 从相邻的 `../csrc/mhc910.asc` 取公共函数。

```bash
(cd .. && bash build.sh)
bash build.sh
bash fast/build.sh
```

## 离线 CPU 对照

只链接 CANN 自带的 CPU 调试库和指令模型。构建使用 clang++，该环境中的 GCC 12 在实例化原生 LoadData3D 模板时出现编译器内部错误。

```bash
bash cpudebug/build.sh
bash cpudebug/run.sh 89267
PACKED=1 bash cpudebug/run.sh 145
PACKED=2 bash cpudebug/run.sh 1214
bash cpudebug/build.sh pipeline5
TOKENS=5 PACKED=2 bash cpudebug/run.sh 5120
```

`compare` 对照单分片 Cube 输出。`pipeline` 每次只运行一个模拟核，将 20 个分片和 6 行依次执行。它直接调用安装目录中的 HcPost、HcPre 的 Cube 计算与第 1 号分支的向量计算、RMSNorm normal 分支。CPU 指令模型不支持 whole 分支的末尾 BF16 CAST_NONE，因此此项检查使用相同的 ComputeRstd 函数、精确展开后的 FP32 输入和主机端 BF16 偶舍入。仿真器对原生归约中 repeatTime 为零的无操作会报提示，完整日志位于 `build/icpu`。

## 设备试验

先将 `ASCEND_RT_VISIBLE_DEVICES` 设置为已分配的单个物理 DIE。脚本使用进程内逻辑 0 号设备。它会用逐个元素的整数位表示比较原生输出与候选输出，还会更换捕图后的输入并测试跨层递推。

```bash
bash probe.sh --modes 140,204 --bench 140,204 --seeds 64 --batches 9 --chain 140,204 --strict 140,204
bash fast/probe.sh --seeds 64 --chain 204 --batches 9
python3 -B report.py exact204.jsonl --native native1.jsonl --micro strict.log
python3 -B report.py fast204.jsonl --native native1.jsonl --micro faststrict.log
```

模式的低三位选择投影。1 表示 K512 分开计算，4 表示 K512 投影加 K1024 平方和并压紧存储，5 表示两者均以 K512 计算并压紧存储。0 与 2 供复现旧版 HF32 平方和误差。3 与 6 分别检查 K32 乘法和 K32 平方和。7 直接调用安装的 HcPre Cube 头文件。

模式加 8 表示标量平方根，加 16 表示旧版归约，加 24 表示向量平方根后标量广播。另加 64 试验固定 20 轮的部分循环展开，另加 128 可在投影方式 4 中提前把首个权重块从 L1 搬入 L0B。第 5 位保留给调试输出，适配器不接受此位。

`report.py` 比较两个本地引擎追踪文件的配置、预热有限值、采样统计、逐 token 一致性与时延，报告不包含 token 序列本身。


在项目根目录复现单次引擎对照时，先将 `DIES` 设为已分配的单个物理设备。

```bash
opts=(--compile '{"mode":0}' --method greedy --out 256 --warmup 64 --repeat 1)
env -u LX_PATCH DIES="$DIES" bash runner/run.sh "${opts[@]}" --trace mhc/exact/replay_native.jsonl
LX_PATCH=mhc.exact.adapter DIES="$DIES" bash runner/run.sh "${opts[@]}" --trace mhc/exact/replay_exact.jsonl
LX_PATCH=mhc.exact.fast.adapter DIES="$DIES" bash runner/run.sh "${opts[@]}" --trace mhc/exact/replay_fast.jsonl
```

## 同进程交替时延复核

后续在 DIE0 用 16 轮次序轮换对照了标准 204、静态 204 以及单向跨核通知实验，详见 [next/README.md](next/README.md) 和 [逐轮数据](next/result.json)。静态 204 在 T=6 与 T=5 的各 16 轮中均领先其他融合版本。推荐优先选择 `LX_PATCH=mhc.exact.fast.adapter`。微测可确认算子自身的相对时延，整机收益仍会受到其他算子与设备状态影响。
