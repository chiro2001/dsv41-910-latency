# 任务 06 · 在 910B3 上先消除单卡 Host 瓶颈

先回答同一台 A2 上的两个问题。单卡跑完整 vLLM 时，CPU 是否让设备等待？保持模型分片不变，首次明显增加的等待出现在哪个物理规模？

**当前只按[最新任务](agent-next.md)执行。** 下文 06A–D 是原有测试设计。 单卡上已有的 slot、sharepair、eppair 微测只能说明这些路径能复现。先测完整引擎，不重跑这些微测，不恢复旧任务，不加载真权重。06B、06C、06D 各有独立入口，前一档通过才启动下一档。一次只运行一个计时实验。

| 任务 | 物理设备 | 执行和验收重点 |
|---|---:|---|
| 06A · P0 | 1 | 找出可消除的 Host 提交和图间等待，改完在单卡独立复验 |
| 06B · P1 | 2 | 首次加入多进程和 HCCL，检查两个 rank 的到达偏差与归约 |
| 06C · P1 | 4 | 检查增加参与者后出现的 CPU、NUMA、路由负载和通信长尾 |
| 06D · P1 | 8 | 标准八进程 EP8，比较逐级增量和历史同口径 dummy 结果 |

## 06E 离线复核

使用新的代码副本，保留 d9ed699 的原干净工作树、镜像和结果目录。06A–D 会校验启动版本，同一个 OUT 中不能切换 revision。将 OUT 指向包含 one、two、four 等子目录的同一轮绝对路径。此命令只读已有 JSON，不读取模型，不使用 Docker 或设备，不更改原数据。四卡已完成时可以先复核到 four，即使八卡目录仍在写入。

```bash
: "${OUT:?原结果根目录的绝对路径}"
python3 -B deploy/ascend/b3_review.py "$OUT" --through four
# 仅当原始八卡任务正常退出并生成 eight/summary.json 时运行下一行
python3 -B deploy/ascend/b3_review.py "$OUT" --through eight
```

按以下优先级汇总。仅记录数值、布尔值、档位和判断，不带路径、原文或摘要标识。

1. **P0 贪心**　逐档检查 flags。cpu_l128_matches_canary 是 CPU 诊断时 off、fused、single 各两次 128→64 贪心相对该档原始 canary 的结果。若 off 自身出现 false，记录参考输出在诊断条件下未复现。两次均 true 也不能证明所有请求稳定。分别记录两个长度的 greedy_matches_off、greedy_candidates_equal、checked_steps。长度 2048 的原始 off 摘要未单独保存，只能复核记录的布尔值与两个候选是否一致。原始产物不含候选逐 token 前缀，首个不同 token 未知。
2. **P0 判据**　checked_steps 只检查输入准备路径。温度 1 的 same_output 与 same_counters 独立列出，禁止据此解释温度 0 的分歧。不能仅凭卡数将差异归给浮点归约。未通过一致性的配置保留为观测值，不宣称已验证加速、精度通过或适合上线。完成复算的退出码只代表记录完整，需另看 flags。
3. **P1 时间**　每档按模式和长度给出正式 mean_ms、p95_ms、seed_means、accept 和 norm4661。分别给出相邻档位正式均值的增量 delta_mean_ms，以及独立诊断中 rank 0 的五段增量 delta_device_rank0_ms。五段依次为 T6 前、T6、图间、T5、T5 后。cycle_ms 已包含五段。指出增长最大的设备窗口，并看 worker_skew_ms 中 execute、target、draft 到达偏差的均值与 P95。缺测字段标为未知。主机 after 和 lookup 可能与设备执行重叠，不能加到设备窗口上，也不能把差额全部归给 HCCL。

出现缺档、原始记录与 summary 不符等错误，先保留报错并说明缺少的证据，不覆盖原件。

### 八卡原始记录复查

先查八卡启动终端里首个异常、完整错误类型和最后成功阶段。分别核对容器退出码、预检和测量组的 done.json、bench 下的汇总和外层 eight/summary.json。时钟采集在独立子进程中，映射不可用只会发出警告，时钟数据要标未知。不能据此解释主进程退出码 1，也不要把已写入的 done.json 当作整个任务成功。

若八卡进程已经结束，保留原目录。每次把 BENCH 指向该次八卡实际包含 plan.json、check、fast-qb-wo-overlap-ep 的目录。原始逐级任务通常为 "$OUT/eight/bench"。单独补跑的目录按实际结构指定。两次分别运行，避免一个错误阻止另一次复核。

```bash
: "${OUT:?原来含 one、two、four 的结果根目录}"
: "${BENCH:?八卡该次包含 plan.json 的目录}"
python3 -B deploy/ascend/b3_review.py "$OUT" --through four --inspect-eight "$BENCH"
```

只读复算会检查原始主机版本、镜像、模型元数据、输入准备代码、预检记录、引擎选项和请求。它只报告 inspect_eight_1 诊断，始终保留 observed_only 为真和 host_exit_verified 为假。不会补写任何文件，不能替代正常验收。若启动版本或记录不一致，保留错误，分开列出能核对的项目。原始八卡的两次 off 贪心重放见 unstable_lengths 和 first_unstable_token。后者只覆盖有完整前缀记录的 off 重放。

检查 inner_replay_verdict。八卡仅跑一个 dummy 组，report.py 会把不稳定的 off 重放写入内层 summary.json 的 failed_comparisons，然后主动报错。脚本会把该字段、不稳定长度和最早分歧位置与原始诊断交叉核对。

| 结果 | 解释 |
|---|---|
| off_greedy_replay_rejected | 内层明确拒绝了不稳定的 off 重放。用终端异常确认它是否导致退出。 |
| no_replay_rejection | 汇总未拒绝重放，若仍退出异常则继续查其他阶段。 |
| inner_summary_missing | 没有内层汇总，查容器收尾、报错和校验流程。仅凭原始重放分歧无法确定退出点。 |

两次分别给出 off、fused、single 在两个长度的四个种子均值、P95、接受长度与 flags，给出 rank 0 设备五段及各 rank 到达偏差。inspect_eight_1 的增量参照四卡。两次八卡之间按相同模式、长度与种子另算差值。若已有主机数据，补充 metadata、lookup、after、缺页及各 NUMA 节点的变化。缺失项留空，不再开新测试补数据。各 rank 同步变慢也可能来自共同等待，暂不归因于缓存、通信或特定设备。

## 单卡启动

在本次提交的独立干净工作树根目录运行。保留已有开发分支和所有实验产物。使用已获准且空闲的 910B3，先核对卡型、占用、CPU 亲和性及节点可用内存。第一轮只占用 DEVICES 的首张，后续按原始顺序取前 N 张。只在对应档位确认空闲，勿停止其他服务、清页缓存或改全局频率。编译和其他负载与计时错开。

复用 04H 组装镜像与 04U 参数。IMG_H 指本地 A2 vLLM-Ascend 0.35 openEuler 的组装镜像，MODEL_DIR 指 1214 W4A8 本地模型目录的绝对路径，DEVICES 是八个不重复的逻辑设备编号，NODES 是按 rank 排列的八个 Engram 分配节点。两个列表都以逗号分隔。先确认 rank 0 绑定正确，保留同一拓扑顺序。ROUND 每次独立启动 06A 取新轮号。脚本只挂载按白名单生成的配置、量化描述与 tokenizer，Engram 缩至 8192 桶，不读取权重分片。

```bash
set -euo pipefail
: "${IMG_H:?本地已组装镜像}" "${MODEL_DIR:?本地模型目录}" "${ROUND:?新轮号}"
: "${DEVICES:?设备列表}" "${NODES:?Engram 节点列表}"
export IMG_H MODEL_DIR DEVICES NODES
OUT="runs/06-r${ROUND}"
P=fast-qb-wo-overlap-ep
TASK=deploy/ascend/b3_compare.py
python3 -B "$TASK" plan --output "$OUT"
python3 -B "$TASK" one --output "$OUT"
python3 -B deploy/ascend/prepare_summary.py "$OUT/one/bench/$P"
```

plan 只检查本地镜像标签、元数据和代码指纹。若原镜像缺所需组件且本地有基础镜像，另取空闲的新标签运行 `./bench8.sh build --soc a2 --version 0.35 --offline --profiles fast-qb-wo-overlap-ep --image "$IMG_H" --build-jobs 4`，再从 plan 开始。已有兼容镜像直接使用。各步默认自动选运行时，可一致指定 `--runtime ascend` 或 `--runtime manual`。默认每个容器 1800 秒。出错先保留日志、最后成功阶段、首个错误和耗时。查清后换新目录，不无条件增加超时或清空缓存。

## 怎么读单卡数据

- 固定 BS=1、DSpark K=5、T6 主干图和 T5 草稿图、真实拒绝采样、20 核、上下文 8192、temperature 1、输出 256。L128 和 L2048 是输入 token 数。每卡保留主干 40 层、草稿 3 层，每层分别有 48 和 16 个完整本地专家。单卡使用逻辑八路分片，SUM 在本地返回，Gather 复制本地分片。
- 每档在同一引擎内先热身并跑普通请求，核对两种长度和两种候选的逐步覆盖，再测 24 个交替请求。种子 77、79 用 off → fused → single，78、80 反向。off 沿用 overlap-ep 的原始输入准备，fused 分开提交输入、页表与元数据，single 将其合并发射。三组都保留 Engram。single 表示准备方式，物理卡数看 physical。off 不能当作官方原生镜像基线。
- 正式指标来自 `one/summary.json` 的 lengths。按长度、模式列 mean、P50、P95、四个种子均值、相比 off 的配对节省、实际接受长度、decode TPS 和 4661/mean_ms。检查 audit、same_output、same_counters、所有 rank 的 fallback 和 greedy_match。温度 1 时报告分歧，不筛掉慢样本。dummy 只作性能观测，不报告模型精度或数值等价加速比。
- 所有诊断在正式请求之后。cpu 统计 L128 的两次短请求，分 inputs、tables、metadata、engram，另列可见的 lookup。total 先在每个 rank 同一步合计前四段，再取最慢 rank。看 wall、线程 CPU、缺页和上下文切换。wall 减 CPU 包含等待与调度影响，不能直接当可节约时间。
- events 对三种模式、两个长度各采一次 96 token 请求。看 before_target、target_graph、between、draft_graph、after_draft 及 worker 时钟。跨步空隙看 after_draft 与下一步 before_target，勿把 CPU 计时再加到设备区间。事件和 profiler 均不计入正式成绩。检查同档 `clock.json` 的 prepare_window，按 rank 报负载高时的频率分布与有效样本数。采不到或映射有歧义写未知，不能拿启动空闲频率替代。
- 首次单卡出数先给简表、主要等待位置和下一项单变量实验。保留全部原始证据。复算已完成的连续档位可用 `python3 -B "$TASK" report --output "$OUT"`，不访问设备和模型。

## 单卡放行条件

1. 先核对 28 条 prepare 记录（4 条检查、24 条计时）、6 条 CPU 记录、三种模式两个长度的事件、T6/T5 覆盖、Engram 注册、W4A8 形状与独立权重。出现回退、丢样或贪心差异先在本档复核并定位。
2. 优先消除真实等待。若 fused 或 single 降低输入提交且缩短设备等待，保留双长度收益更稳的方案。若提交已短但仍有空隙，按事件位置检查 Engram 准备或查表与 H2D、同步读回、拒绝采样和下步调度。若 wall 高而线程 CPU 低，对齐缺页、切换、亲和性及内存放置做单变量对照。只在必要时单独采短 trace，正式结果不带 profiler。不能仅凭微测正常推断大页、NUMA 或权重加载是根因。
3. 改动后先用原命令新轮号复测单卡。两个独立启动都要给出三组按种子配对的 mean 与 P95，说明收益能否复现。若最优方案的前端仍持续拖慢 T6、长尾明显或两轮排序反转，继续留在单卡。若两轮已稳定，端到端收益与事件证据相符，或证据显示 Host 工作已被设备计算覆盖，记录剩余空隙与依据后才扩卡。Host 工作完全被覆盖时无需追求 CPU 计时为零。
4. 若主干或草稿图本身占主导，再比较 20 核下的专家排布、共享专家重叠和预取。已有[草稿 W1 微测](../probes/engine8/draft_w1/README.md)限定 24 核 910C，移植到 20 核需重排分块、校验并在完整图复测。不能直接套用 910C 的成绩。

## 扩卡操作

沿用通过单卡验收的最后一轮 OUT、镜像、代码、模型元数据和设备顺序。每档单独执行，禁止循环连跑。代码、镜像、放置或分片配置改变后，重建同版本的单卡对照。每次只占用指定前缀，结束后确认本次容器已退出。

| 前置条件 | 在原 shell 中执行 |
|---|---|
| 06A 已通过并写明依据 | `python3 -B "$TASK" two --output "$OUT"` |
| 06B 已核对双进程、通信覆盖和时延变化 | `python3 -B "$TASK" four --output "$OUT"` |
| 06C 已复核，八张设备均可独占 | `python3 -B "$TASK" eight --output "$OUT"` |

每档读取本档的 `summary.json`、`clock.json` 和 `comparison.json`。后者包含所有已完成档位和 adjacent_delta_ms。逐长度、逐模式报告首个跳变档位、增量、最慢 rank、execute/target/draft 到达偏差、T6/T5 与空隙变化。出现无法解释的回退，先在当前规模检查慢 rank、实际拓扑、路由负载和通信，必要时独立采集短 trace。真八卡再区分每步 88 次归约的到达等待与传输，优先看 T6/T5 边界。

1 卡为单 worker，2、4 卡引入多进程及实际规模的 HCCL，SUM 仅覆盖物理参与者，Gather 重复分片补到逻辑八路。前三档 KV 固定 1 GiB，八卡走标准 EP8 并按 0.90 显存比例规划 KV。扩卡增量混有进程调度、通信、专家负载、缓存和采样差异。缩小后的 Engram 不能重现真实大表的主存压力。真权重验收另行安排。
