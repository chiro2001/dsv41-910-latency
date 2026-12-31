# 实现与验证指南

本仓库包含昇腾 910B / 910C 的 Ascend C 算子、vLLM-Ascend 插件、独立探针与测量工具。[README](README.md) 说明当前性能、历次吞吐变化、优化搜索方法和适用范围。完整的 40 层常驻开发版尚未收录。不要把仓库的默认启动命令写成该版的复现命令。

## 开始修改前

1. 用 `git status -sb -uall` 确认分支及已有改动。只改与本次任务相关的文件，保留他人修改、未跟踪探针和原始结果。
2. 根据任务阅读[实验索引](docs/experiments.md)和[计时协议](docs/measurement.md)。涉及多机协作时对照[任务记录](docs/agent-next.md)的版本和适用范围。历史任务及命令示例不表示已获准启动作业。
3. 明确对照版本、数据形状、上游生产者、下游消费者和预期变化。修改缓冲区或同步时逐项核对发布、读取、复用、跨路可见性及代次。保留原路由、求和顺序、舍入点、随机数与 KV 回滚语义。

## 按任务选择入口

| 任务 | 入口与核验方式 |
|---|---|
| 40 层常驻版的离线核验 | [模块索引](probes/engine8/resident40/README.md) · [W1 回放与整步配对](probes/engine8/resident40/replay/README.md) · [W2 与词表头](probes/engine8/resident40/kernel/README.md) · [草稿](probes/engine8/resident40/tail/README.md) · [调度](probes/engine8/resident40/schedule/README.md)。生成调度图时区分合成输入与实测 |
| 引擎集成与真实权重 | [worker 插件](runner/) · [八路运行指南](docs/agent-bench8.md) · [执行入口](bench8.sh)。先核对权重版本、可用设备、镜像与并行方式 |
| 专家和跨层通信 | [八路流水](probes/engine8/ep_pipeline/README.md) · [分组实验](probes/engine8/ep_pipeline/PAIR.md) · [逐步审计](probes/engine8/ep_pipeline/step_audit.py)。区分算子内核、图回放和完整引擎 |
| W2 收尾至下一层投影 | [合成输入探针](probes/engine8/gather_boundary/)。对照原生归约、AllGather 后固定顺序求和、融合求和。单列原生归约次序带来的差异，另两条路径逐位配对 |
| 单算子与历史记录 | [单设备微测](docs/micro-910.md) · [离线复核](docs/reproduce.md) · [逐算子计时](docs/agent-bench8.md#逐算子计时和反馈)。保留各自的模型、权重和测量边界 |

## 验证顺序

**离线检查**。在仓库根目录运行相关用例。前两条分别运行常驻版合成测试和专家流水整步审计。第三条同时运行常驻版测试并复核历史记录。都只依赖 Python 和 NumPy，不加载模型。

~~~sh
python3 -B probes/engine8/resident40/verify.py
python3 -B -m unittest discover -s probes/engine8/ep_pipeline -p test_step_audit.py
bash bench/verify_public.sh
~~~

**设备验证**。仅在用户指定并已核实可用的资源上运行。先查占用及作业范围，沿用已配置的环境。用独立输出目录保留构建清单和对照。先逐位核对，再用相同输入、路由和多种子交错计时。用少路、单算子或局部图筛选，完整成绩只来自同机八路引擎。

**完整验收**。1214 W4A8 dummy，TP8 + EP8，BS1，DSpark K5，T6 + T5，真实拒绝采样，自然专家路由。逐请求核对输出、接受计数、步数、图覆盖、代次与回退。通过参考校验后固定设备库，正式计时关闭参考计算和诊断插桩。两档各用种子 77–80，每请求输出 256 token。用 `single` 相邻入口间隔，逐请求去首尾各三步，再按输入长度合并。报告均值、最近秩 P95、实际接受长度、`4661 / mean_ms` 归一 TPS、首 token 时延与回退。真实权重、合成接受和诊断数字分开列出。

## 文档和提交

- 更新性能时说明配置、实现是否已收录、计时边界和验证状态。分项数据与反例留在对应模块，操作步骤放在本页或专项指南。
- 选择明确的文件路径暂存，检查 `git diff --cached --check` 和实际差异。把独立探针、生产路径和文档分开提交，测试随对应实现一起提交。
- 不提交模型、凭据、内部路径、主机信息、私有资料、原始日志、未脱敏数据、用户提供的参考文章或生成的设备库。发布和外发按用户授权执行。
