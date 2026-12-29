# 910B3 四卡 off 贪心复测

只回答原始输入准备路径在同一进程中能否重现贪心输出。使用[逐级扩卡实验](b3-compare.md)原四卡的设备顺序、镜像、元数据和分片。以 4 个物理 rank 模拟逻辑 TP8+EP8，Engram 为 8192 桶，KV 每 rank 1 GiB。保留主干 40 层、草稿 3 层、DSpark K=5、T6 和 T5 图。

## 执行

在当前代码的独立副本根目录，指定原 06 轮次根目录 `OUT`、未使用且位于原目录外的 `NEW`，以及原 W4A8 元数据目录 `MODEL_DIR`。原始四卡记录应包含 `four/inputs.json` 与 `four/bench/fast-qb-wo-overlap-ep/canary.json`。使用原本地组装镜像，vLLM-Ascend 0.35 openEuler。只读取配置、量化说明和 tokenizer。不读权重分片，不拉镜像，无需重编镜像，首次启动仍可能有 Triton 编译和图捕获。

```bash
: "${OUT:?原始 06 轮次根目录}" "${NEW:?原目录之外的新结果目录}" "${MODEL_DIR:?本地模型元数据目录}"
export MODEL_DIR
python3 -B deploy/ascend/b3_replay.py "$OUT" "$NEW" --plan
```

核对预检列出的四张卡均已分配且空闲。预检仅读原记录、本地镜像及元数据，不启动引擎、不创建结果目录。原有镜像 ID、配置、运行代码指纹、分片元数据或部署参数不一致会拒绝启动。允许新入口本身使用更新的 Git 版本。确认无冲突后只启动一次。

```bash
python3 -B deploy/ascend/b3_replay.py "$OUT" "$NEW"
```

默认容器超时 1200 秒。失败时保留新目录和 `engine.log`。若需重试，另建新目录，勿清缓存、修改原记录或与其他计时任务并发。

## 指标

- 一个引擎共十个固定请求。先 L128 再 L2048，每种长度使用同一输入，温度 0、seed 77、输出 64 token。每组依次为首个参考、两次普通重放、两次开启 CPU 分段计时的重放。L128 的参考沿用本次启动的预热。L2048 的参考在本次进程重新生成，原 06 没有保存对应的 off 摘要。整个过程中只用 off，不启动 fused、single 或 profiler。
- `summary.json` 给出新旧 L128 canary 配对 `previous_canary_vs_reference`、各长度 `all_equal` 以及 `comparisons` 中全部十对比较。先看 `ordinary_a_vs_ordinary_b` 与 `cpu_a_vs_cpu_b`，再看各自相对 reference 的结果。首个分歧 `first_different_token` 从 1 计，相等时为 null。两次均偏离同一参考仍可能彼此相同。程序退出 0 仅表示记录完整。
- `replays.jsonl` 逐请求保存本次输出前缀摘要、步数和 CPU 诊断的逐 rank 样本。只读 `summary.json` 即可汇报复现情况。没有必要分享输入、输出、摘要、原始日志和环境配置。
- 该实验缩短了原本的请求序列，不能证明长时间运行的稳定性、确定漂移来自草稿还是主干，或将差异归因于浮点归约、通信、主机内存。CPU 诊断总是晚于普通重放，若仅 CPU 阶段有分歧，还需区分插桩与执行顺序。不要将这些短请求当作稳态性能或真实精度。

## 本地自检

```bash
python3 -B -m unittest discover -s deploy/ascend -p 'test_b3_replay.py'
```

仅使用合成记录和模拟 RPC，不需要 Docker、模型或设备。
