# 当前任务 · A2 慢态快测（06O）与 A3 16-DIE 八路零权重快测（07A）

**A3 八路测试已正式解除暂停，本轮双机（A2 与 16-DIE A3）均可独立推进零权重快测，不加载真实权重、不重建镜像、不清缓存、不修改系统设置。**
- **A2 侧（06O，~45 秒）**：针对 `06N-1 (R69)` 揭示的慢态卡全栈退化（`local_a` 亦慢 3–6×、`uva` 慢 15×、`dma2m` 慢 300×），运行修复后的 `b3_dma_bypass.py`（新增 `vec_local2m` 纯 AIV 拷贝对照）+ 跑前/跑后只读 `npu-smi` 频率/功耗/温度核查。
- **A3 侧（07A，16-DIE 机型取 8 个空闲 DIE，~2–3 分钟）**：复用已有 `v0.35.0rc1-a3-openeuler` 基础镜像，直接完成 8 路 A3 核心算子 + 88 次归约（`core`）、宿主查表/拷贝（`host`）与确定性归约开销（`comm-det`）三项零权重快测，建立 A3 八路硬件通信与宿主通路基线。

使用独立干净的最新 `main` 副本。已完成项（A2 06F–06M、06N-1）不重跑。

---

## A2 · 06O 8 卡 SDMA vs AIV 绕行快测 + 芯片频率/功耗只读核查（零权重，~45 秒）

**P0** 按顺序执行一次（只读采集脱敏数值，不修改任何系统设置）：
- 核心判据一目了然：
  - 若慢态卡上 `local2m`（SDMA）慢 3–6× 而 **`vec_local2m`（AIV HBM）与 `uva_kernel`（AIV UVA）保持快态** → 坐实为 **SDMA 通道退化**，且 `uva_kernel` 可软件绕行；
  - 若连 **`vec_local2m` 也慢 3–6×** 且 `npu-smi` 显示 AICore/HBM 降频或功耗受限 → 坐实为 **芯片级降频/限功**；
  - 若 `vec_local2m` 快而 `pin_*` 与 `uva_kernel` 均慢 → 坐实为 **PCIe 链路降速/主机侧通路退化**。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?原 8 路逻辑设备顺序}" "${ROUND:?新整数轮号}"
OUT="$PWD/runs/06o-r$ROUND"
test ! -e "$OUT"
# 1) 跑前只读记录各卡频率/功耗/温度（本地留存，汇报时仅脱敏报逻辑 rank 对应 MHz/W/C）
mkdir -p "$OUT"
npu-smi info > "$OUT/smi-before.txt" 2>&1 || true
for dev in ${DEVICES//,/ }; do
  echo "=== dev $dev ===" >> "$OUT/freq-before.txt"
  npu-smi info -t common -i "$dev" >> "$OUT/freq-before.txt" 2>&1 || true
done
# 2) 运行 8 卡零权重 8 路径绕行快测（新目录 $OUT/bypass）
env -u MODEL_DIR python3 -B deploy/ascend/b3_dma_bypass.py --devices "$DEVICES" --output "$OUT/bypass" --timeout 300
# 3) 跑后只读复核频率/功耗/温度
npu-smi info > "$OUT/smi-after.txt" 2>&1 || true
```

- **A2 汇报要点**（命名 `dsv41-910-a2-R<轮号>-06o.txt`，脱敏，仅报逻辑 rank 0..7 与数值，不报物理卡号/Bus-Id/路径）：
  1. `bypass/summary.json` 中全部 8 项（`pin_before`、`pin_after`、`pin_18k`、`acl_host_dma`、`reg_dma`、`uva_kernel`、`local2m`、`vec_local2m`）以及 `uva_pair_p50_us` 的 8 路 P50 / P95 / max 与 `spikes_ge_1ms`。
  2. 对比慢态 rank（若有）的 `local2m`（SDMA）vs `vec_local2m`（AIV HBM），以及 `pin_before/pin_after/acl_host_dma/reg_dma` vs `uva_kernel`（AIV UVA），直接回答上面三条判据落入哪一类。
  3. 脱敏汇报跑前/跑后各逻辑 rank 的 AICore/HBM 频率（MHz）、功耗（W）、温度（C）是否存在个别卡异常或降频。完成后待命，不重试。

---

## A3（16-DIE）· 07A 八路零权重基线快测（core + host + 确定性归约，~2–3 分钟）

**P0** 在 16-DIE A3 环境上，先只读检查 `npu-smi info` 确认所选 8 个逻辑 DIE（优先同一拓扑域/连续 8 DIE）全部空闲、无其他容器或推理进程占用，复用已有 `v0.35.0rc1-a3-openeuler` 基础镜像，不构建新镜像、不加载权重。如本机需要自定义 Docker 包装命令，通过 `DOCKER_BIN` 传给 `--docker`（默认 `docker`）。

```bash
set -euo pipefail
umask 077
: "${A3_DEVICES:?8 个空闲 A3 逻辑 DIE 编号，逗号分隔}" "${ROUND:?新整数轮号}"
DOCKER_BIN=${DOCKER_BIN:-docker}
OUT="$PWD/runs/07a-a3-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
npu-smi info > "$OUT/smi-before.txt" 2>&1 || true

common=(--soc a3 --version 0.35 --offline --docker "$DOCKER_BIN" --comm-world 8 --devices "$A3_DEVICES" --timeout 420)
# 1) 核心算子 + 88 次 HCCL 归约基线
env -u MODEL_DIR ./bench8.sh quick-check "${common[@]}" --output "$OUT/core"
python3 -B deploy/ascend/feedback.py --quick "$OUT/core" --round "$ROUND" --dest "$OUT/core-report"
# 2) 宿主查表与拷贝基线（检验 A3 是否存在慢卡退化）
env -u MODEL_DIR ./bench8.sh quick-check "${common[@]}" --host-path --output "$OUT/host"
python3 -B deploy/ascend/feedback.py --quick "$OUT/host" --round "$ROUND" --dest "$OUT/host-report"
# 3) 8 路确定性归约开销对照（inherit vs HCCL_DETERMINISTIC=true）
env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --hccl-mode deterministic --output "$OUT/comm-det"
python3 -B deploy/ascend/feedback.py --comm "$OUT/comm-det/comm.json" --soc a3 --round "$ROUND" --dest "$OUT/comm-report"
```

- **A3 汇报要点**（命名 `dsv41-910-a3-R<轮号>-07a.txt`，脱敏，不泄露主机名、物理卡号、路径或进程名）：
  1. `07A-1 (core)`：8 路 `copy128m`、`h2d2m`、`wo_b`、`w1_6`、`w2_6`、`reduce88` 的中位数、最慢 rank 及 P50 / P95（单位 µs）。
  2. `07A-2 (host)`：8 路 `hbm_pair`、`uva_pair`、`uva_hot_pair`、`graph2m`、`local2m`、`wall_stage` 的中位数、最慢 rank 及 P50 / P95，明确回答 A3 8 路是否存在类似 A2 的跨卡 2–300× 慢卡退化。
  3. `07A-3 (comm-det)`：`inherit` 与 `deterministic`（`HCCL_DETERMINISTIC=true`）在 8 路 A3 下的 88 次归约耗时对比与确定性增量（ms）。
  4. 若 16-DIE 设备存在占用或三项中任意一项失败，立即停止并保留首条异常与已完成部分数字汇报，不重试。完成后待命，准备后续 A3 八路 dummy 整模对照。

---

## 历史已完成项（不重跑）

### A2 · 06N-1 既有 06I `dma18k`/`uva`/`local` 离线复核（已完成，R69，证实慢态卡 `local_a` 亦慢 3–6×）
### A2 · 06M 八卡 `HCCL_DETERMINISTIC=true` 完整交叉对照（已完成，R68，精度全绿，慢态复现）
### A2 · 06L 四卡 `HCCL_DETERMINISTIC=true` 完整交叉对照（已完成，R67，全绿通过）
### A2 · 06K 既有 06I `dma2m` 突发样本位次离线复核（已完成，R65）
### A2 · 06J 四卡 `off` 开启 `HCCL_DETERMINISTIC=true` 贪心重复性测试（已完成，R66）

## A2 · 06G 四卡 off 贪心复现（已完成，R63）

**P0** 经核对公开仓库提交历史，`deploy/ascend/weights.py` 中的 `dummy_snapshot` 自 `d9ed699` 至当前 `main` 无任何修改。因此 R61 观测到的 `checkpoint.metadata_sha256` 差异（旧 `501bc8b1...` 对当前 `eee50d36...`）并非快照代码演进所致，而是 `MODEL_DIR` 指向的元数据目录与原 `06` 轮次不同（例如不同版本元数据、`DUMMY_FILES` 可选文件 `chat_template.jinja` / `configuration.json` 增删，或原 `d9ed699-dirty` 工作树存在本地未提交改动）。

1. **只读 CPU 核对（不占 NPU）**：在当前干净 `main` 副本上对本机已有的候选元数据目录逐一计算快照摘要，检查哪一份复现旧摘要 `501bc8b1...`；若原 `06` 轮次工作树仍保留，顺便只读检查其 `git diff -- deploy/ascend/weights.py`。
   ```bash
   python3 -B - "$CANDIDATE_MODEL_DIR" <<'PY'
   import sys
   sys.path.insert(0, "deploy/ascend")
   import weights
   print(weights.dummy_snapshot(sys.argv[1])["metadata_sha256"])
   PY
   ```
2. **执行一次四卡复现**：若找到匹配旧摘要的元数据目录，将其设为 `MODEL_DIR`，按下方原命令先跑 `--plan` 核对四张设备且确认空闲后，只启动一次 `b3_replay.py`。复用原四卡镜像，不要修改 `b3_replay.py` 绕过校验。
   ```bash
   set -euo pipefail
   umask 077
   : "${BASE06:?含原 four/ 的 06 轮次根目录，不能用 06F 的 OUT}" "${ROUND:?新整数轮号}" "${MODEL_DIR:?复现旧摘要的元数据目录}"
   export MODEL_DIR
   NEW="$PWD/runs/06g-r$ROUND"
   python3 -B deploy/ascend/b3_replay.py "$BASE06" "$NEW" --plan
   # 核对四张设备后执行
   python3 -B deploy/ascend/b3_replay.py "$BASE06" "$NEW"
   ```
3. **汇报与止损**：
   - 执行成功后先报 L128、L2048 两次普通重放是否相同、两次 CPU 诊断是否相同、各自与本次首条参考的首个分歧位置，再报新旧 L128 参考是否相同。
   - 若本机所有候选元数据目录均无法复现 `501bc8b1...`，仅脱敏回报 `DUMMY_FILES` 各文件是否存在及与旧快照的差异类别（不泄露本机路径，不绕过校验，不启动容器），直接转入 06I。

## A2 · 06I 宿主查表与拷贝的 CPU 亲和性交叉对照（已完成，R64）

**P0** 等 06G 退出并保留结果后执行（06G 跳过或失败不阻塞 06I）。禁止与其他设备测试并行。全程仅用已有 0.35 openEuler 基础镜像，不加载模型、不拉权重、不启动 vLLM。

- **动机**：06H 已证实设备内 `local2m` 全卡稳定在 36–38 µs、单卡 `graph2m` 慢 rank 随会话迁移且换图可恢复（无 16.7 ms 突发），而 06F 的 `host` 路径（含 216 MiB `HostUvaBuffer` 表）同时复现了 rank 1 查表/同步慢 2–3× 与 rank 4 的 16.7 ms `graph2m`。本项使用仓库既有的 `quick-check --host-path --host-nodes ... --host-cross ...`（`stage_version=3`，详见[交换 CPU 节点](quick-ep8.md#04e-交换-cpu-节点)），在同一进程内固定图检验 CPU 亲和性与首次触页位置对 `dma2m`、`uva` 和 `reg` 的因果影响。
- **执行**：仅在本地只读查出 8 张逻辑设备按顺序对应的近端 CPU NUMA 节点，组成逗号分隔列表 `HOST_NODES`；再构造对调/远端节点列表 `SWAP_NODES`（`SWAP_NODES != HOST_NODES`，至少对调 06F/06H 观测到的慢 rank 与快 rank 所在节点；节点编号保留在本地，不写入回传文本）。依次运行 `cross-ab` 与 `cross-ba` 各一次：
  ```bash
  set -euo pipefail
  umask 077
  : "${DEVICES:?06F/06H 的八个逻辑设备，沿用原顺序}" "${ROUND:?新整数轮号}"
  : "${HOST_NODES:?8 个逻辑设备各自近端 CPU 节点，逗号分隔}" "${SWAP_NODES:?对调或远端 CPU 节点，逗号分隔}"
  [[ "$HOST_NODES" != "$SWAP_NODES" ]]
  OUT="$PWD/runs/06i-r$ROUND"
  test ! -e "$OUT"
  mkdir -p "$OUT"
  common=(--soc a2 --version 0.35 --offline --comm-world 8 --devices "$DEVICES" --timeout 600)
  env -u MODEL_DIR ./bench8.sh quick-check --host-path \
    --host-nodes "$HOST_NODES" --host-cross "$SWAP_NODES" "${common[@]}" --output "$OUT/cross-ab"
  python3 -B deploy/ascend/feedback.py --quick "$OUT/cross-ab" --round "$ROUND" --dest "$OUT/cross-ab-report"
  env -u MODEL_DIR ./bench8.sh quick-check --host-path \
    --host-nodes "$SWAP_NODES" --host-cross "$HOST_NODES" "${common[@]}" --output "$OUT/cross-ba"
  python3 -B deploy/ascend/feedback.py --quick "$OUT/cross-ba" --round "$ROUND" --dest "$OUT/cross-ba-report"
  ```
- **汇报要点**：
  - 分别标出 `cross-ab` 与 `cross-ba` 的 `stage_version=3`、27 项完整度；给出全部 8 个逻辑 rank 中最慢 rank、对调伙伴和对照 rank 在 `dma2m_{a_a,a_b,a_again,b_a}`、`uva_{a_a,a_b,a_again,b_a}`、`reg_{a_a,a_b,a_again,b_a}`、`local2m` 上的 P50 / P95（单位 µs）。
  - 明确回答：(1) 近端绑定下（`a_a` in `cross-ab`）是否消除 2–3× 查表偏斜与 16 ms 级 `dma2m` 突发；(2) `a_a → a_b → a_again`（固定源/图、切换调用线程）与 `a_a` 对 `b_a`（固定调用线程、切换分配位置）哪一项主导慢态；(3) 只报脱敏数字、逻辑 rank 和锁页状态，不报物理节点编号与映射地址。完成后待命，不重试、不开新引擎。

## A2 · 06H 同一批内存的并发和逐卡拷贝（已完成，R62）

**P0** 等 06G 退出并保留结果后执行。06G 如失败也可以独立测 06H。禁止和别的设备测试同时跑。全程只用已有 0.35 openEuler 基础镜像，不拉权重，不启动 vLLM。若 06F 的逐 rank 快报尚未复核，另用下方离线脚本补齐 rank 1 和 4 的数字，勿重跑 06F。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?06F 的八个逻辑设备，沿用原顺序}" "${ROUND:?新整数轮号}"
OUT="$PWD/runs/06h-r$ROUND"
test ! -e "$OUT"
env -u MODEL_DIR python3 -B deploy/ascend/b3_dma.py --devices "$DEVICES" --output "$OUT" --timeout 300
```

- 06F 中 `graph2m` 是图内从锁页主存拷贝到设备。一次重放连续拷贝八段，每段 2 MiB，事件耗时除以 8。它不执行 Engram 查表。请把它与 `uva_pair` 单独分析。
- 06H 在同一进程中固定设备目的地址，保留两块同时存活的锁页主存 A/B。依次测八路并发、每次仅一个 rank 执行、逆序八路并发。`graph2m` 和 `graph2m_recapture` 使用 A 同址、不同图，`graph2m_b` 使用 B，`eager2m` 用 A 图外对照，`local2m` 用设备内拷贝对照。另七路在逐卡阶段只等 CPU 屏障。每窗口预热 3 次，正式 16 个图或等量图外调用，前后核对内容。
- 只报告 summary.json 中三个阶段的各项 P50、P95，列出 rank 1、4 和最慢 rank，注明单位 µs/2 MiB。P95 取最近秩，此处为最大样本。核对同一 rank 换图、换源、改为独跑后异常是否持续。检查并发阶段的 `host_overlap_fraction` 和 `overlap_insufficient`。这是主机发起到同步完成的墙时交集占最长窗口的比例，不能证明设备真正在并行。重叠不足时不判断并发争用。
- 只作传输诊断。不同分配不保证位于不同 NUMA 节点，拷贝异常也不能单独解释引擎慢步。失败保留首条异常和阶段。完成后等待，不重试、不开新引擎。

## A2 · 06F 主机查表与原生算子对照（已完成）

**P0** 在同一台 910B3 上顺序运行两项。第一项完成就单独给出查表快报，第二项不等反馈。两项各一轮，每项内部已有 32 个样本。使用原有 0.35 openEuler 基础镜像，只在查表时可能有首次 Triton 编译。不加载模型，无需启动 vLLM。每项均使用新的输出目录。不恢复历史任务。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?原顺序的八个逻辑设备}" "${ROUND:?新整数轮号}"
OUT="$PWD/runs/06f-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
common=(--soc a2 --version 0.35 --offline --comm-world 8 --devices "$DEVICES" --timeout 420)
for part in host core; do
    flags=()
    if [[ $part == host ]]; then flags=(--host-path); fi
    grep -E '^(allocstall[^ ]*|compact_(stall|success|fail)|pgmajfault) ' /proc/vmstat >"$OUT/$part.before" || true
    env -u MODEL_DIR ./bench8.sh quick-check "${common[@]}" "${flags[@]}" --output "$OUT/$part"
    grep -E '^(allocstall[^ ]*|compact_(stall|success|fail)|pgmajfault) ' /proc/vmstat >"$OUT/$part.after" || true
    python3 -B deploy/ascend/feedback.py --quick "$OUT/$part" --round "$ROUND" --dest "$OUT/$part-report"
done
```

1. 比较 `host/quick.json` 各逻辑 rank 的 `hbm_pair`、`uva_pair`、`uva_hot_pair`、`wall_hbm`、`wall_uva`、`wall_copy`、`submit2m`、`graph2m`、`local2m`。给出 rank 1、其余七路中位数及最慢 rank，分别列 P50 和 P95，单位 µs。设备成批查表与含同步的单次墙时分开。这里每头 131072 行，约 216 MiB 的两层表，UVA 与 HBM 使用不同入口。不能据此认定小表引擎的慢因。
2. 比较 `core/quick.json` 的 `wo_b`、`w1_6`、`w2_6`、`copy128m`、`h2d2m` 和 `reduce88`。最后一项为整串归约，不能加回引擎时间。记录两个命令窗口的系统计数增量，包含初始化与释放。无前后读数写未知。它们无法单独证明稳态发生内存规整。
3. 报告两份结果时分开标记 host 和 core。只提供脱敏数字，不提供设备地址、路径和日志。遇到失败留存第一条异常、失败阶段和已完成数据，不重试整轮。完成后继续 06G。

### 06F 复核（无需设备）

在 host 一项完成后就能执行。若此前已有两项数据，直接复算。使用本轮 06F 输出根目录，并将 EIGHT_PROFILE 指向历史八卡实际含 `prepare-cpu.jsonl` 的测量组目录。两项可分别运行，旧八卡的样本和本轮微测不得当作同一次运行。

```bash
python3 -B deploy/ascend/b3_quick.py --quick-root "$OUT" --focus 1
python3 -B deploy/ascend/b3_quick.py --cpu-dir "${EIGHT_PROFILE:?含旧八卡 prepare-cpu.jsonl 的目录}" --focus 1
```

先核对 `uva_pair`、`hbm_pair`、`wall_copy` 与 `local2m` 是否在同一 rank 变慢。复核脚本会从每个 rank 的原始 32 个样本校对 quick.json，列出目标 rank 与另七路中位数、两者比值、并列最慢 rank。旧引擎中，按模式和重复分别列出同一步相对另七路的墙时差中位数、线程 CPU 和缺页次数。只看汇总，勿公开原始文件。CPU 插桩、查表、通信等待和设备执行可能重叠，不能相加。

## A2 · 06G 四卡 off 贪心复现

**P0** 复用原四卡镜像和 8192 桶 dummy 元数据。按[四卡重放说明](b3-replay.md)先只读预检，看到原设备清单且确认空闲后只启动一次。若 06F 正在执行，先让它自然完成，勿切换其工作树。使用最新 main 的独立干净副本。无需再跑 06A–E 或其他四卡配置。

```bash
set -euo pipefail
umask 077
: "${BASE06:?含原 four/ 的 06 轮次根目录，不能用 06F 的 OUT}" "${ROUND:?新整数轮号}" "${MODEL_DIR:?原元数据目录}"
export MODEL_DIR
NEW="$PWD/runs/06g-r$ROUND"
python3 -B deploy/ascend/b3_replay.py "$BASE06" "$NEW" --plan
# 核对四张设备后执行
python3 -B deploy/ascend/b3_replay.py "$BASE06" "$NEW"
```

先报 L128、L2048 两次普通重放是否相同、两次 CPU 诊断是否相同，各自与本次首条参考的首个分歧位置，再报新旧 L128 参考是否相同。仅为固定输入的重复性诊断。失败保留已完成记录与失败阶段。退出后继续 06H，暂不跑完整八卡引擎或真实权重。

## A2 · 06E 历史复核（已结束）

1. **P0**　从独立副本先执行[离线复核](b3-compare.md#06e-离线复核)到 four，不等八卡。报告首个贪心分歧的模式及长度。输入准备覆盖与输出一致性分别判断。
2. **P0**　检查八卡非零退出码。时钟警告本身不抛异常。按[八卡原始记录复查](b3-compare.md#八卡原始记录复查)定位第一个失败点，分别保留两次八卡结果。禁止手工生成缺失的成功标记。
3. **P1**　逐长度、模式、种子汇报步骤均值、P95 和设备五段时间。先比两次八卡，再比四卡和八卡。说明最先增长的设备区间和主机阶段，区分不确定性。快慢状态同时保留。不要根据一次回暖断定页缓存是根因。复核后等下一项安排。

## A2 · 06A–D 原始顺序（留作复现）

1. **P0 · 06A**　先在一张 910B3 上启动完整 vLLM。固定逻辑 TP8+EP8 和每卡权重，用 dummy 比较 off、fused、single。先给单卡结果和主要 Host 开销，再在单卡上迭代。首轮出数不触发扩卡。
2. **P0 · 单卡验收**　按[单卡放行条件](b3-compare.md#单卡放行条件)核查输入准备、Engram、图间等待和 P95，独立启动复验。残留 Host 瓶颈继续在单卡解决。保留最终版单卡结果作为扩卡起点。
3. **P1 · 06B → 06C → 06D**　依次用 2、4、8 张卡。每档验证覆盖、慢 rank 和相邻增量再决定是否继续。首个异常档先定位，不跳档。八卡使用标准八进程引擎。

## A3 · 任务 05

**暂停 05A 至 05F，等待明确的恢复指令。** 设备后来空闲、代码更新或 A2 完成都不触发自动重试。保留现有准备工作和失败记录，不启动设备测试或后台轮询。重新获准后，按 [A3 八路验收](paired-a3.md)复核设备分配和占用，复用已准备的镜像与元数据，从缺少的独占对照开始。

## 历史记录 · A2 任务 04（不再执行）

已收到 04Z。**04Z2 仅离线复算这轮 control 和 one，完成后等待。** 不重建、不加载权重、不启动容器、不占用 NPU、不编译，不延长超时。下方历史任务和轨迹检查都不触发重跑。

1. 分别查两组 `fast-qb-wo-overlap-ep/engine.log` 中所有 `LX_COMPILE` 事件。汇总 compiler 的 rank、status、seconds，以及 reselected、sample_equal、installed 各自的 rank 集合和重复次数。缺失事件如实记录。若 one 没有 compiler 事件，不能判定已经进入编译。
2. 各组按同一时区整理进程启动、首个 worker、模型初始化开始与完成、首末编译事件、草稿模型、图捕获、首个请求和最后日志。报告相对启动的秒数和最长的两段日志间隔。没有时间戳的事件可以用前后日志界定区间，标明估算。核对容器限时从何时起算以及从最后日志到退出经历多久。找不到证据的阶段记为未知。
3. 如已有异常，报告首条错误类型及所在阶段。不要将最后一条日志当成卡点，或将两次独立运行的差异归因于监听器。仅汇总脱敏数字与判断，标为 04Z2。若日志缺失，说明缺失项后停止。

可用以下命令逐组提取编译事件的行号和字段。将 `LOG` 指向相应的 engine.log。

```bash
python3 -B - "$LOG" <<'PY'
import json, sys
with open(sys.argv[1], errors='replace') as f:
    for line_no, line in enumerate(f, 1):
        for part in line.split("LX_COMPILE ")[1:]:
            try:
                x, _ = json.JSONDecoder().raw_decode(part.lstrip())
            except ValueError:
                print(line_no, "incomplete")
                continue
            print(line_no, *(x.get(k) for k in ("mode", "rank", "event", "status", "seconds")))
PY
```

### 已有轨迹的补充核对

**先查 #87 第二次收集前的空段。** 已观察到同一配置连续多步由相同 rank 最晚到达。核对同一步慢、快两个 rank，在 `_plan_lookup` 后每个 `_slot_pair` 的 CPU 调用、入队、实际发射和设备起点。用同一进程的关联号及流信息，保留 #80 和其他 rank 对照。区分主机提交滞后、队列等待和设备依赖。没有主机轨迹时只描述可见任务的空段。不能把该空段和其他 rank 在同一次通信里的等待相加。先核实与未开启 profiler 的正式运行是否同一现象。

[图间元数据对照](quick-ep8.md#图间元数据的单设备对照)供单独安排的合成实验使用，不自动触发设备任务。保留既有分工，避免重复运行。04N 结果见[单设备记录](micro-910.md#910b3-的-20-网格复测)。该单设备对照无需加载模型。

### 以下为 04 的历史排查步骤

**04E 交换对照**　保留系统缓存和当前机器配置，不执行 `drop_caches`、迁页、重注册现有模型内存或新的权重加载。先用 CPU 完成下方 04C 两次栈切换的复算。若已完成默认与绑核的四次对照，先在本地补齐慢 rank 的 `registered_pair`、`uva_recheck`、`local2m`、`graph2m_end`，以及三项锁页状态。再按[交换 CPU 节点](quick-ep8.md#04e-交换-cpu-节点)做无模型交叉对照。若已执行过，请直接复用。

**04C 图间空段定位**　让已启动的锁页和绑核对照继续运行。同步用 CPU [复算两次栈切换](quick-ep8.md#04c-两次栈切换)，复用原生 dummy 的八路 CSV。优先记录慢 rank 和一个先到 rank 的空段前后算子、平均时长、最大时长。已有数据不足时注明缺项即可。无需重采、构建或加载权重。

**04C 补充对照**　先完成当前单组诊断和本地分析。若锁页拷贝在图内依然很慢，特别是慢 rank 在变化，卡空闲后优先做[锁页与 CPU 亲和性](quick-ep8.md#04c-锁页与-cpu-亲和性)。先测继承配置下两种分配方式。能核实拓扑再做 CPU 亲和性对照。无需加载模型，无需重建镜像，不开启新的全量测试。

**若 dummy 也出现持续慢步**　继续已有的主机对照和单组诊断。在已有诊断进程的慢步期间可并行取一次 [CPU 等待样本](quick-ep8.md#已有容器的主机等待)。不改配置，不影响已经完成的结果。若没有合适的进程，跳过此项。无需因此重新启动。

**当前先做本地 profiler 分析**　见 [04C 的分析步骤](quick-ep8.md#04c-本地-profiler-分析)。完成已启动的进程，复用保存的请求、设备事件、CSV 和时间线。若没采过，先判断 dummy 能否复现。仅在可复现又缺少证据时，补采一个 dummy 组。保留两种长度。暂停新的真实权重加载。顺带核对已有日志里的 Engram 存储类型和每 rank 容量，见 [主机路径对照](quick-ep8.md#04c-主机路径对照)。[工作线程计时](quick-ep8.md#主机与设备分别计时) 随下一次正常重建生效，无需为它重跑。

**04 补充**　已完成 04A 的设备无需再跑整套。若看到锁页拷贝抖动，先完成正在跑的 04B，再执行 [04C 主机路径对照](quick-ep8.md#04c-主机路径对照)。沿用 04B 已有镜像和计时数据。此项只用基础镜像，不再加载模型，不变更服务器配置。先记录 04B 的每组耗时和对照结果，再决定是否需要权重。

**可以与上述工作并行**　用 [CPU 复算](quick-ep8.md#复算已有记录) 补上 03A 双组和已完成 04B 的首尾时长，一次即可。保留已有结果，切勿因此重建镜像或重跑。若 04B 仍在进行，先取 03A，04B 完成后用新版简报即可。

**当前执行[任务 04](quick-ep8.md)。** 已启动的同镜像原生对照正常完成，复用已有通信数据。暂缓尚未开始的 03C 及单独的评测加载。先运行免编译、无权重的 `quick-check` 和有针对性的单算子，再做八卡 dummy。真实权重留给定位和验收。以下 03 供复查已有记录。

## 历史任务 03 · EP8 候选

03A 性能、03B 通信、03C 重放与精度的旧命令仅供已有结果复核。新一轮按 04 执行，拉到提交不自动重复整套测试。

## 03A · 先出一组，再跑原生对照

首选 `fast-qb-wo-overlap-ep`。以 L128、L2048 的平均 step 等权选组。这个配置保留八路通信，主干和草稿都使用 EP8，路由专家 W4A8 与共享专家并行。单分片、双分片上的实验核不在本轮启用。第二组是同镜像的 `native-ep`。两组只做必要的通信预检、算子校验、热身 canary 和正式计时。**先给第一组观测值，不等原生组、重放或精度结果。**

- 只使用获准且空闲的同机 8 个 910B3 设备和已核验的完整 1214 W4A8 权重。按[八卡指南](agent-bench8.md)先核对设备、拓扑、主机内存、共享内存、Engram 和镜像。没有空闲设备时只做计划与已有结果的离线检查。不要停服务或挪用设备。
- 统一 BS=1、DSpark K5、T6 主干与 T5 草稿图、真实拒绝采样、Engram 主机卸载。W2 为 K2304。使用 20 核专家网格及原生归约。禁用额外诊断、路由采集与 profiler。
- 若已有同一执行代码、同配置的正式结果，先核对并复用。原生对照必须与候选来自同一计划和同一镜像。跨目录比较只记观测值。若只来得及加载一次，用 `--profiles fast-qb-wo-overlap-ep` 替换下面的 `--suite first-ep`，单组结束查看 `summary.json`，无配对。

在仓库根目录用 Bash。预设 `MODEL_DIR`、`DEVICES` 和新整数轮号 `ROUND`。已核对基础镜像、构建版本和功能标签的现成镜像可通过 `BENCH_IMAGE` 指定。否则使用本次独立镜像名，缺少时离线构建一次。先核对计划中的组序和参数。

```bash
set -euo pipefail
umask 077
: "${MODEL_DIR:?1214 权重目录}" "${DEVICES:?已分配的八个设备}" "${ROUND:?新整数轮号}"
[[ "$ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
BASE=quay.io/ascend/vllm-ascend:v0.35.0rc1-openeuler
OUT="runs/ep8-03a-r$ROUND"
[[ ! -e "$OUT" ]]
common=(--soc a2 --version 0.35 --offline --base-image "$BASE" --devices "$DEVICES")
model=(--suite first-ep --kernel-cores 20 --draft graph --hccl-mode inherit --sum-method native
       --lengths 128,2048 --tokens 512 --repeat 3 --seed 77 --temperature 1.0
       --context 8192 --memory 0.90)
if [[ -n ${BENCH_IMAGE:-} ]]; then
  docker image inspect "$BENCH_IMAGE" >/dev/null
else
  BENCH_IMAGE="dsv41-8rank:a2-ep8-03-$(git rev-parse --short HEAD)-r$ROUND"
fi
args=("${common[@]}" "${model[@]}" --image "$BENCH_IMAGE")
env -u MODEL_DIR ./bench8.sh plan "${args[@]}"
if ! docker image inspect "$BENCH_IMAGE" >/dev/null 2>&1; then
  ./bench8.sh build "${args[@]}" --build-jobs "${BUILD_JOBS:-8}"
fi
BENCH_ID=$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")
printf '03A output=%s\n' "$OUT"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --output "$OUT" || status=$?
printf '03A exit=%s\n' "$status"
```

快报在启动原生组前打印，标志为 `FIRST_EP`。同目录的 `summary-fast-qb-wo-overlap-ep.json` 保留首组数据。可在另一个终端设置相同的 `OUT` 和 `ROUND`，直接导出首组。两组完成后再导出同轮审计。以下命令均不加载模型。

```bash
python3 -B deploy/ascend/feedback.py --run "$OUT" --profiles fast-qb-wo-overlap-ep \
  --brief --round "$ROUND" --assessment observe
# 两组都完成后
python3 -B deploy/ascend/feedback.py --run "$OUT" --brief --round "$ROUND" --assessment observe
```

- 每组记录构建、加载秒数、八个 rank 的专家网格、Wo / paged 回退，按输入长度分别列 step 样本数、mean、P50、P95、真实 decode tok/s、平均接受长度、折算 tok/s（4661 / mean_ms）和峰值显存。核对 T6、T5 全图及两长度各 3 次、每次生成 512 个 token。
- `greedy_match=null` 表示缺同轮基线。`greedy_replay_match=null` 表示未测重放。03A 只给观测值。canary 不一致时保留非零退出和失败标记。检查、启动、算子或资源失败时停止后续有相同障碍的加载，记录首个失败组、阶段和错误类型，仅导出完成组。不要覆盖或重跑整个目录。

## 03B · 卡间通信

先检查同配置已有八路 `summary.operators.md` 和各组 `operators/<长度>/ranks.json`。缺失时可在 03C 同次采集。对 L128 和 L2048 分别记录 88 个归约边界、主干与草稿注意力和 FFN 的平均间隔合计、逐段最大间隔与均值差、平均归约时长，以及各 rank 最慢次数。归约包含等待，不把差额重复相加。另列词表收集、共享流和重叠量。诊断周期与正式 step 分开。

如缺少同环境下的八路 ABBA 对照，核对[单机对称组网和 AIV 适用条件](agent-bench8.md#无权重八路通信对照)。条件不满足则跳过。使用上面的 `common` 和独立轮号，无需权重。

```bash
: "${COMM_ROUND:?通信轮号}"
[[ "$COMM_ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
COMM_OUT="runs/ep8-03b-r$COMM_ROUND"
env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --comm-world 8 --output "$COMM_OUT"
python3 -B deploy/ascend/feedback.py --comm "$COMM_OUT/comm.json" --soc a2 --round "$COMM_ROUND"
```

报告实际展开顺序、每轮 88 次连续归约的均值和 P95、穿插计算的增量、跨 rank 与跨轮一致性。通信探针不更改整模归约，也不用于推算整模性能。

## 03C · 重放、八路归因和 GSM8K-200

已有同构建、同参数配对诊断时只复核。否则在 03A 完成、设备空闲且有足够磁盘空间后，用原镜像另跑一次配对，最多两次模型加载。沿用上面的 `args` 和新轮号。若仅测了 03A 单组，先保留首组观测值，机时足够时将 `args` 中的选组参数恢复为 `--suite first-ep` 再做完整配对。测量结束后才采集重放、设备事件和八路 Level0 轨迹。

```bash
: "${DIAG_ROUND:?诊断轮号}"
[[ "$DIAG_ROUND" =~ ^[1-9][0-9]{0,4}$ ]]
[[ "$(docker image inspect --format '{{.Id}}' "$BENCH_IMAGE")" == "$BENCH_ID" ]]
DIAG_OUT="runs/ep8-03c-r$DIAG_ROUND"
status=0
./bench8.sh run "${args[@]}" --model "$MODEL_DIR" --diagnose --rank-trace \
  --output "$DIAG_OUT" || status=$?
printf '03C exit=%s\n' "$status"
python3 -B deploy/ascend/feedback.py --run "$DIAG_OUT" --brief --round "$DIAG_ROUND"
```

只完成一组时给最后一条命令加 `--profiles <已完成组>`。核对同长度贪心重放、首个分歧位置、同种子输出和接受计数，保留 `failed_comparisons`。对比 target、draft、图间间隔和 03B 所列指标。未通过重放或 canary 的速度只作观测。

沿用已有获准的 GSM8K-200 评测程序与固定题序，复用有效结果。没有配对数据时按同构建、同 EP8 参数各评一次，官方 8-shot chat、温度 0、最多输出 512 token。按既有 `####` 提取和数值归一规则对比两组正确数、同题翻转及解析失败数。缺题集或评测程序时标记待测。以下命令只附上已完成评测的计数，不运行评测或改变数值审核结果。

```bash
python3 -B deploy/ascend/feedback.py --run "$DIAG_OUT" --brief --round "$DIAG_ROUND" \
  --gsm8k "native-ep=${NATIVE_CORRECT:?原生正确数}/200" \
  --gsm8k "fast-qb-wo-overlap-ep=${FAST_CORRECT:?候选正确数}/200"
```

仅保留审核后的数值摘要。原始日志、轨迹、设备信息、题目、生成内容和权重留在测量端。完成后停止，未测项单列，不循环。
