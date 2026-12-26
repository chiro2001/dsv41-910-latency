# 八卡实测任务和结果回传

内网执行者每次更新仓库后先读此页。通用环境、模型和回滚步骤见 [Agent 指南](agent-bench8.md)。此页给出本轮增量。相同任务和相同构建已有结果时，复用已完成的组，不重复加载模型。

## 当前任务 01

1. **先导出已有的完整六组结果**。优先包含 `fast-qb-wo-add-ep` 和 `fast-qb-wo-add-dq` 的那轮，按下文导出。这一步只需 Python 标准库，无需 Docker 和 NPU。
2. 若八路机器已完成两种布局的 Wo 和分页校验，且确认 W2 为 K=320，补齐下面的同构建分核对照。已经在跑同组实验时等它结束。仅有 K=288 环境时改用 `--suite overlap-ep`。
3. 卡时允许时另做一次 [无权重通信对照](agent-bench8.md#无权重八路通信对照)。独立保存该轮 `comm.json`。不得让通信探针与模型测试争抢设备。

以下命令沿用已授权的 `MODEL_DIR`、`DEVICES` 和本地 0.35 openEuler 基础镜像。自动区分 A2/A3。输出目录必须是新目录。

```bash
OUT="runs/pair-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)"
./bench8.sh all --version 0.35 --offline --kernel-cores auto \
  --profiles native-ep,fast-qb-wo-add-ep,fast-qb-wo-overlap-ep,native,fast-qb-wo-add-dq,fast-qb-wo-overlap-dq \
  --diagnose --operators --lengths 128,2048 --tokens 512 --repeat 3 \
  --temperature 1 --seed 77 --context 8192 --memory 0.90 --output "$OUT"
```

## 生成一份可核对的反馈

在最新仓库根目录执行。将 `OUT` 设为该轮实际结果目录，`ROUND` 为执行方使用的整数轮号。历史轮次使用实际镜像提交号，不会把导出程序的版本当成测试版本。

```bash
python3 deploy/ascend/feedback.py --run "$OUT" --round "$ROUND" --assessment observe
```

- 结果默认在 `runs/feedback/`。标准输出给出文件名、字节数和 SHA-256。文件名包含项目、设备系列、轮号、类型、UTC 时间和内容摘要前 12 位。
- 正式测试若仅因贪心配对或重放失败而返回非零，仍运行导出命令。导出程序在临时目录重新计算审计，保留不合格的配对。结果中的 `lowest_observed_step` 仅按均值排序。判断加速有效性需查 `failed_comparisons`、同布局原生对照和精度。不要删掉失败轮次。
- 遇到中途启动错误时可加 `--profiles native-ep,fast-qb-wo-add-ep`，按实际情况只列完成的组。注明未完成的组名和已脱敏错误类型。缺原生基线时不声称已验证提速。
- `--assessment` 只记录执行方建议。可选 `observe`（观察）、`retest`（复测）、`rollback`（回退）和 `review`（待复核）。该标记不会改变审计结论。
- 通信探针另行导出。A3 机器把下面的 `a2` 改成 `a3`。

```bash
python3 deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 --round "$ROUND"
```

## 回传范围

1. 先在本地复核生成的 JSON。保留实际步时、P95、实际吞吐、接受长度、按 4.661 折算吞吐、显存、阶段和已启用的通信诊断。另附一小段结论，写明该轮触发的回退、首次分歧位置、精度样本量和建议。没有测的项目直接注明未测。
2. 只通过项目负责人指定并批准的结果通道上传已复核的文件。导出脚本只写本地文件。上传时保留原文件名，记录成功回执 ID、文件名、字节数和 SHA-256。按轮号区分不同测试。使用通道原有的鉴权方式。
3. 不提交上传地址、鉴权信息、内部主机名、IP、绝对目录、原始日志、原始 profiler 数据、权重、输入输出文本、请求 ID 或业务路由。不要把内网原始数据作为 Git 提交、Issue 或 PR 公开。发现异常时只反馈脱敏的错误类型、发生阶段和复现条件。
