# 当前任务 · 08C.4 单独补测候选精度，核对上下文上限

原生组的 200 条输出已收到完成情况。保留第一轮速度配对、本轮原生精度与候选首次失败的原始记录，不重跑原生组。先用下方单组命令离线评分，再只加载候选一次。不要执行全局缓存清理，不要改系统、资源限额、运行时或隔离策略。沿用 08A 的授权和空闲核验。

主机分配失败还不能证明是文件缓存导致。先核对本次先前进程均已退出，以及主机可用内存、不可回收内存、锁页量、内存限额与余量、已记录的内存不足事件。只读检查，只报脱敏容量和错误类别。若余量不足或其他作业繁忙，先报阻塞。余量充足时复用同一镜像、完整权重、环境和题序，在新目录单独重试候选，保留首次失败。若仍失败，不继续反复加载。

`NATIVE_RUN` 设为含原生输出及原始 `plan.json` 的运行根目录，`EVAL_IDS` 指向同一份 200 题输入。复用 08B.1 中从开头到定义 `args` 为止的环境和初始化命令，选新轮号。下方命令替换该节的双组运行。评分在已有且能读取相关文件的离线评测环境执行，不需要设备。

```bash
: "${NATIVE_RUN:?原始运行目录}" "${EVAL_IDS:?已制备的固定题序}" "${GSM_DATA:?已核验题库}"
test -s "$NATIVE_RUN/native-ep/eval-finish.json"
test "$(awk 'END{print NR}' "$EVAL_IDS")" = 200
python3 -B deploy/ascend/gsm_fixed8.py score --data "$GSM_DATA" --model "$REAL_MODEL" \
  --run "$NATIVE_RUN" --profile native-ep
candidate=(--profiles fast-qb-wo-ep --context 8192 --lengths 128,2048,7930
           --repeat 4 --real-scenes --diagnose --eval-prompts "$EVAL_IDS")
./bench8.sh plan "${args[@]}" "${candidate[@]}" >"$OUT/candidate-plan.json"
./bench8.sh run "${args[@]}" "${candidate[@]}" --output "$OUT/candidate"
./bench8.sh audit --output "$OUT/candidate"
python3 -B deploy/ascend/gsm_fixed8.py score --data "$GSM_DATA" --model "$REAL_MODEL" \
  --run "$OUT/candidate" --reference-run "$NATIVE_RUN"
```

只报告两组各自的准确率、正确数、未解析数、截断数、达到长度上限数和对错转换数。分次加载的精度对照单列，完整速度对照沿用已有同轮数据。请从已有结果补报 08C.3 各档固定场景的数值。

### 上下文口径更正

`deploy/ascend/engine.py` 将命令行的 `--context` 写入 `max_model_len`。本轮看到的 8192 是此次运行设定值。请只读核对权重配置中的 `max_position_embeddings`、模型实际使用的文本配置与引擎支持范围，并确认 KV 日志中单请求可用的 token 数。多组缓存不能简单相加，不按显存比例外推。若仍缺可靠上限，先回报配置与容量字段和已测下界。若模型和引擎均支持且内存、窗口足够，完成精度后继续按 08C.3 选档和 08B.2 实测。使用新的输出目录，报告实际最长成功请求和最先失败的档位。不要把 8192 或 KV 预算直接当作最大已验证上下文。未获准的运行条件下只做离线核对。

---

## 08C.3 执行真权重精度与上下文验证

已收到同轮配对结果和题库准备情况。现在继续执行，原有授权、隔离、空闲与窗口条件均满足后即可开始，无需再次等候选型或评分器确认。A2 只协调，不占用设备。保留既有性能组和已经生成的 `fixed8-v1` 题序。不要中断已启动的组，使用新的输出目录，继续按 08A 的原有约束核验环境，不改系统或运行策略。

1. 优先完成 08B.1 的两组真实精度测试。确认本地同一份 `EVAL_IDS` 是 08C.2 生成的 200 条输入，把该变量传给原命令，让两组各加载一次，同时做引擎审计、`real_pair.py` 和 08C.2 的 `gsm_fixed8.py score`。若之前只测过速度，这次必须补测两组精度，不要把配对一致率当成准确率。先报各组正确数、总题数、无法提取答案数、长度截断数和两组差异。用上轮已保存数据补报每档固定请求的 TTFT、TPOT、实际输出速度、接受长度和接受率。
2. 接着完成 08B.2。速度与配对结果已选定 `fast-qb-wo-ep`，如新一轮有精度或路径异常须先报差异，保留原生对照。使用现有模型配置上限和引擎启动日志中八路最小的可用 KV 容量，单位均为单请求 token。先执行以下选择代码，再按 08B.2 生成长度并运行。只统计实际成功的长度。若容量字段受当前 8192 设置截断、单位含混或缺失，请先回报原始字段名、单位及数值，不用总显存按比例外推。

```bash
WINNER=fast-qb-wo-ep
: "${MODEL_LIMIT:?模型上下文上限}" "${KV_LIMIT:?八路最小可用 KV token 数}"
[[ $MODEL_LIMIT =~ ^[1-9][0-9]{0,8}$ && $KV_LIMIT =~ ^[1-9][0-9]{0,8}$ ]] || exit 1
CTX=$(( (MODEL_LIMIT < KV_LIMIT ? MODEL_LIMIT : KV_LIMIT) / 128 * 128 ))
printf 'CTX=%d\n' "$CTX"
```

若 `CTX` 不超过 8192，已有 7930 输入、256 输出和 6 个保留位的成功记录即可作为下界。不要重复该组。若超过 8192，按 08B.2 一次加载，从 2048、16122、32506 等长度中选择适用档位，最后一档用 `CTX-262`。当验收窗口仅够一组时优先精度，报出剩余项。另补报 08C 要求的常驻核移植条件清单。按下文只回传脱敏数字、协议、阶段和阻塞类别。

---

## 08C.2 补齐离线精度评测

继续执行下方 08C.1 与 08C。优先恢复既有 GSM8K-200 题序、八示例与评分器。缺少原协议材料、但本地有获准使用的 [GSM8K 固定版本](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) 原始文件时，可单列 `fixed8-v1`。按原文件顺序用训练集前八题作对话示例，评测测试集前 200 题。两组使用相同的 tokenizer 和聊天模板、上下文 8192、温度零、最大输出 512。单独报告该协议，不与历史准确率合并或计算提升。

制题前设置 `GSM_DATA` 为已有 `train.jsonl` 和 `test.jsonl` 的目录，`EVAL_IDS` 为新建输入文件的路径。制题与评分均离线完成。制题在下方 08B.1 配对前执行，评分在两组结束后执行。脚本检查两份源文件的 SHA-256 及条数，评分时核对制题输入摘要、输出序号、运行参数及结束原因。

```bash
umask 077
python3 -B deploy/ascend/gsm_fixed8.py prepare --data "$GSM_DATA" --model "$REAL_MODEL" --output "$EVAL_IDS"
# 使用上述 EVAL_IDS 完成下方 08B.1 的两组运行
python3 -B deploy/ascend/gsm_fixed8.py score --data "$GSM_DATA" --model "$REAL_MODEL" --run "$OUT/pair"
```

按 `####` 后首个数值提取答案，去千分位逗号后按字符串比较。回报原有精度指标及协议名，数据、答案、分词输入输出均留在本地。若题库或本地依赖不满足，清除未生成的 `EVAL_IDS` 变量，先做速度与贪心验证。不要中断运行中的组。已完成性能组无需为此重跑性能。

## 08C.1 请立即核对执行源码并继续 08C

已收到 08A 和协调反馈。请两端分别确认本次补充。已启动的组保留结果，不中断、不重复加载。既有隔离问题仍待处理时先回报核查情况，须确认获准运行的隔离条件满足 08A 才能启动下一组。不要修改守护进程、权限或安全策略。

`57c7e640c203e26bd465b49e056c57e514fae209` 的 Git 对象包含两个脚本和两处选项注册。请在实际执行环境的仓库根目录运行以下核对，检查执行目录及使用的源码副本。镜像内预装代码或旧拷贝不能代表当前提交。结果只报四个文件的存在性、内容是否一致和帮助开关是否可见。

```bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git rev-parse HEAD
for name in host engine real_scenes real_pair; do
    f="deploy/ascend/$name.py"
    git cat-file -e "HEAD:$f"
    test -f "$f"
    test "$(git rev-parse "HEAD:$f")" = "$(git hash-object "$f")"
    echo "$name OK"
done
git grep -n -- '--real-scenes' HEAD -- deploy/ascend/host.py deploy/ascend/engine.py
python3 -B deploy/ascend/host.py run --help | grep -- --real-scenes
(cd deploy/ascend && python3 -B -m unittest test_real_pair test_real_scenes)
```

若对象存在但工作目录缺文件或不一致，在已有获准的本地项目空间新建独立干净检出，保留原工作树和结果，重新核对。若执行环境只收到任务文字，按原有方式同步包含本页的完整 main 源码，再检查。若仍失败，先报失败步骤，不删选项伪装完成。旧版固定请求可保留为单独对照，只有包含真实场景记录的组才能执行本轮离线复核。GSM8K 材料未齐按下文先做速度与贪心验证，不以其他题目替代。原有全部安全与回报要求继续生效。

---

## 08C 更新八路真权重端到端验证

请队列主执行者领取包含本页的干净最新 main，先回报短版本和当前阶段。A2 负责协调，先接续下方 08A 只读检查，再按 08B 的全部命令和验收要求执行原生 `native-ep` 与当前场景入口支持的优化候选 `fast-qb-wo-ep`。保持原单机 A3 八路专用环境、完整 1214 W4A8 真权重、0.35 镜像、TP8+EP8、BS=1、DSpark K=5、T6/T5、自然路由和真实拒绝采样。每次启动前确认授权、隔离、空闲和显存，条件不足立即回报具体阻塞。

本轮沿用 08B 测量 TTFT、TPOT、实际输出速度、接受长度与接受率、完整 decode step 均值和 P95、GSM8K-200 精度及上下文容量。固定长度和四条自然结束任务分别报告。完整 step 与 TPOT 按下文各自口径统计，归一化 token/s 使用 4661 除以 step 毫秒数。已完成的同版本、同配置组可复用，注明时间间隔和环境变化，补齐缺项。若上轮正在执行，保留当前组结果并接续。完成首组即可先发脱敏数字快报，完成后释放资源并待命。

同时只读盘点 R397 常驻核移植到真权重所需条件，报告现有镜像兼容性、完整权重布局和 Engram 支持、八路通信与拓扑、8192 上下文边界、真实路由与接受采样、精度核验入口及缺失项。R397 在 dummy 完整引擎上达到 L128 / L2048 的 8.31444 / 8.88371 ms，尚未提供可直接执行真权重的公开入口。本轮不运行该实验绑定，不修改或绕过 dummy 限制。移植条件只作缺项回报，不影响先完成现有候选的真实测试。

完成 08B.1 后，在同一个 shell 下执行以下离线复核，不占用设备。

```bash
python3 -B deploy/ascend/real_pair.py "$OUT/pair" >"$OUT/pair-check.json"
```

脚本会按长度和种子核对固定请求、输入摘要、八路图路径和场景统计。报告每档 `paired` 的 `total`、`output`、`counters`、`both`。不一致时分列报告绝对值，任何一项不符都不能认定候选通过。脚本不替代引擎审计、自然结束场景或 GSM8K 评分。按两档完整 step 的均值和 P95 比较通过精度门槛的方案。若两档胜者不同，分别报告。未经真权重核验的 R397 不参与排名。08B.2 的上下文验证使用本轮通过核验的胜者，若结论不一致则保留原两组分别验证，条件不足时先报已测下界。

复用下方 08A/08B 全部命令、评分和回传约束，使用新的轮号及输出目录。通过原有获准渠道回传人工检查过的数字与错误类别，文字与 JSON 均可。不要公开主机、设备、路径、镜像标识、原始提示和输出、日志或权重。

---

## 执行步骤 · 08B 单机 A3 真权重部署、时延和精度

请队列主执行者确认领取版本并协调本轮。A2 不占卡。先完成下方 08A 的只读核查并立即报告，即使前次尚未领取也按此顺序执行。只有指定的原 A3 专用环境唯一匹配、当前获准、隔离正常、八路全空闲且窗口足够时，才可继续。每次启动前再查预约、进程及显存，条件不满足只报阻塞，不换机器、不挤占资源、不改系统或运行策略。既有隔离问题未解决时不运行。只用已有获准的 0.35 A3 镜像及完整 1214 W4A8 真权重。不得用元数据、缩小 Engram、模拟拓扑或固定接受率代替。不要开放网络服务。

## 08B.1 同配置对照

用包含本任务和 `--real-scenes` 的干净 main，检查脚本来自同一版本。单机八个 910C DIE、TP8+EP8、BS=1、DSpark K=5、T6/T5、概率草稿与真实拒绝采样、自然路由、无前缀缓存。两组依次独立加载一次，复用各自引擎评测。这里选取支持真实权重的原生与 Q_B、Wo_A、Wo_B 优化路径。实验性 dummy 专用 Fast8、四路 W1 和自定义通信不适用，禁止关闭其限制。下列命令是本地离线引擎测量，不含 HTTP、排队和网络耗时。

```bash
set -euo pipefail
umask 077
: "${ROUND:?新轮号}" "${A3_DEVICES:?已核准的原八路}" "${REAL_MODEL:?完整真权重}" "${IMG_07C:?已有的兼容组装镜像}" "${DOCKER_BIN:?已获准的运行入口}"
test -z "$(git status --porcelain --untracked-files=no)"
git rev-parse --short HEAD
ID=$("$DOCKER_BIN" image inspect "$IMG_07C" --format '{{.Id}}')
test -n "$ID"
OUT="$PWD/runs/08b-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
args=(--soc a3 --version 0.35 --offline --image "$ID" --docker "$DOCKER_BIN"
      --runtime "${RUNTIME:-auto}" --devices "$A3_DEVICES" --model "$REAL_MODEL"
      --weights real --hccl-mode deterministic --sum-method native --draft graph
      --memory 0.90 --seed 77 --temperature 1 --tokens 256 --timeout 7200)
eval_args=()
if [[ -n ${EVAL_IDS:-} ]]; then
  test -r "$EVAL_IDS"
  test "$(awk 'END{print NR}' "$EVAL_IDS")" = 200
  eval_args=(--eval-prompts "$EVAL_IDS")
fi
pair=(--profiles native-ep,fast-qb-wo-ep --context 8192 --lengths 128,2048,7930
      --repeat 4 --real-scenes --diagnose "${eval_args[@]}")
./bench8.sh plan "${args[@]}" "${pair[@]}" >"$OUT/plan-local.json"
./bench8.sh run "${args[@]}" "${pair[@]}" --output "$OUT/pair"
./bench8.sh audit --output "$OUT/pair"
```

首个错误即停，保留已完成组和错误阶段，禁止绕过检查。若仅配对精度门限未通过，仍需离线评分和报告已有结果，不能宣称通过或给加速比。首组完成即可先发脱敏数字快报。结束释放本轮资源。

- **精度**。按[现有 GSM8K-200 方案](quick-ep8.md#04d--真权重一次加载兼做性能和精度)准备本地官方 8-shot chat 固定顺序输入，优先两组都用相同的 `EVAL_IDS`。温度 0、最多 512 token、允许 EOS。用同一 tokenizer 和既有 `####` 数值规则评分。报两组正确数、分母、准确率、解析失败、截断数、对变错和错变对数量。截断数取同组 `eval-finish.json` 中的 `length`。另报 `at_max_tokens`，恰好在第 512 个 token 自然结束的请求仅计入后者。若已开跑的版本未记录停止原因，将截断数标为未知。另报 canary、各长度两次贪心一致性、跨组首次分歧位置、同种子输出及接受计数匹配数。缺少评测材料时报告具体缺项，可先做速度与贪心配对，GSM8K 明确标待测。不能以贪心一致代替准确率。
- **固定输入**。按组与输入长度分别读 `real-scenes.json` 的 `fixed`。每个请求产生 256 token。报请求数、TTFT 与 TPOT 均值和 P95、加权 TPOT、实际 decode TPS、端到端 TPS、实际接受长度和接受率。完整 decode step 报样本数、均值、P50、P95、按 4.661 归一的 TPS。使用八路调度对齐且 T6/T5 捕图通过的连续执行入口间隔，每请求首尾各去三步，按逻辑首路聚合。与 audit 核对，勿用图事件或 TPOT 代替。
- **自然结束**。另报 `natural` 的同项指标、是否应用对话模板、实际输入输出总 token、达到上限数和步数不足的请求数。`tasks` 按写作、编程、推理、摘要顺序另列四条请求各自的耗时与接受情况。每条任务允许 EOS，输出上限 512。TTFT 取首 token 延迟，TPOT 是首末 token 时间差除以输出数减一，单 token 请求排除在 TPOT 外。decode TPS 使用总后续 token 数除以总解码时间，端到端 TPS 使用总输出数除以总生成墙钟时间。接受长度为 1 加接受草稿数除以草稿轮数。小样本 P95 仅作观测。
- **环境与容量**。两个版本分别报模型配置允许的最大上下文、启动设定、KV 可用 GiB 和引擎估计 token 容量、已完成最大输入及实际总长度。区分估算与实测。真实负载和固定长度分表，注明未含服务网络开销。

## 08B.2 验证上下文

08B.1 成功且窗口允许时，按 08C 选定通过核验的组并设为 `WINNER`，每组用相同镜像、权重和内存比例，依据日志中 KV 容量和模型配置上限选择不超过二者的最大可行上下文，向下对齐 128，记为 `CTX`。若不超过 8192 或容量未知则只报告已测下界和原因。用一次加载由短到长验证，若资源不够，记录首个未验证点与原因。只在每个候选输入长度加 256 输出及 6 个保留位不超过设定时纳入。

```bash
: "${CTX:?先核对模型与引擎上限}" "${WINNER:?按 08C 选择已核验的组}"
[[ "$WINNER" == native-ep || "$WINNER" == fast-qb-wo-ep ]]
(( CTX > 8192 && CTX % 128 == 0 ))
lens=2048
for n in 16384 32768 65536 131072 262144 524288; do
  if (( n < CTX )); then lens+=",$((n-262))"; fi
done
lens+=",$((CTX-262))"
./bench8.sh run "${args[@]}" --profiles "$WINNER" --context "$CTX" \
  --lengths "$lens" --repeat 1 --real-scenes --output "$OUT/capacity-$WINNER"
```

按完成的请求逐档报告，失败时保留先前完整请求及首次失败类型。模型声明值、可分配 KV 数和成功请求下界不能相互替代。只交人工检查过的数字摘要、短版本、退出码和错误类别。不得发送主机、地址、进程、设备编号、路径、镜像标识、原始文件、提示、答案、分词序列或权重。不得使用公开提交回传。完成或阻塞后待命，不重复派发。

---

## 前置检查 · 08A 核实 A3 真权重测试条件

请队列主执行者领取，先报领取版本。A2 只协调，保持空闲。请在本地确认项目指定的原单机 16 DIE A3 专用测试环境（沿用 07C-b / 07D 的资源记录）是否仍可用。只检查已知目标，无法唯一确认目标就报待确认，不到其他机器尝试。

1. 仅在本地现有授权内核对使用窗口和占用。检查原四卡各双 DIE 的八路是否全部空闲、无占用预约和其他作业。核对独立测试环境的隔离状态，若前一轮的管理问题未处理或授权不清，报阻塞。不要改变任何守护进程、权限、隔离、网络、驱动或运行策略，不干扰其他实例。
2. 只读检查已有 vLLM-Ascend 0.35 A3 组装镜像、完整 1214 W4A8 safetensors、已重组的 Engram、配套 tokenizer、GSM8K-200 固定 8-shot 输入和本地评分器。可用最新 main 的 `./bench8.sh plan --soc a3 --version 0.35 --offline --weights real --model "$REAL_MODEL" --profiles native-ep,fast-qb-wo-ep --devices "$A3_DEVICES" --draft graph --lengths 128,2048 --tokens 256 --repeat 4 --context 8192` 做 CPU 预检，输出仅本地保留。
3. 先给出 08A 脱敏文字快报，含版本、目标是否唯一、授权、隔离、资源空闲、镜像、权重、题集和评分器是否就绪。缺少任一项也要回应。不要发送主机、地址、设备号、路径、标识、原始记录、输入输出或模型材料。08A 不占用设备，不加载整模。通过后接续上方 08B。

---

## 历史状态 · A2 单形状归约已完成

06ZN、06ZO 均已验收。16 个分块下 T5 和 T6 独立重放通过，[结果与限制](../probes/engine8/direct_sum/README.md#a2-isolated-replay-timings)已记录。当前无新增内网任务。下方命令仅供复现。

---

## 已结束 · A2 06ZO 单独测 T6，内网 A3 继续暂停

06ZN 已收。T5 的八路中位数 9.1572 μs，最慢一路 9.1586 μs。06ZM 的 T6 已打印 HOP 行，说明完整通过该形状的校验，但只留下 rank 0 的 9.307 μs。请以 06ZN 的相同条件只测 T6，取得全八路数据。使用干净最新 main、原 06Z 镜像与原八路顺序，仅在已授权且空闲时执行一次零权重任务。不改系统或运行策略。完成或首错后回传并待命，资源不足只报阻塞。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zo-r$ROUND"
test ! -e "$OUT"
rc=0
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" --prime-entry --graph-poll --isolate 6 \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" || rc=$?
printf 'exit=%d\n' "$rc"
grep -E '^(MAPPINGS_READY|ENTRY_PRIMED|SUM_STAGE|FIRST_MARKERS|VERIFY_FAILED|HOP )' "$OUT/engine.log" || true
if [[ $rc == 0 ]]; then cat "$OUT/direct.json"; fi
exit "$rc"
```

回传 `dsv41-910-a2-R<新轮号>-06zo.txt`，附版本、退出码、上述筛选行，成功附 direct.json。请保留最后一个 SUM_STAGE 行记录总时长。仅发脱敏汇总，不发原始日志、路径或设备及进程标识。

---

## 已结束 · A2 06ZN 单独测 T5，内网 A3 继续暂停

06ZM 已收。16 分块 T6 已通过校验，9.307 μs 仅为 rank 0 的中位数。T5 预热后达到整组 220 秒超时。请拉取干净最新 main，沿用 06Z 镜像和原八路顺序，仅在已授权且空闲时单独执行 T5 一次。零权重，不加载整模，不改系统策略。保留相同超时、校验和样本数。完成或首错后回传待命，缺资源只报阻塞。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zn-r$ROUND"
test ! -e "$OUT"
rc=0
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" --prime-entry --graph-poll --isolate 5 \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" || rc=$?
printf 'exit=%d\n' "$rc"
grep -E '^(MAPPINGS_READY|ENTRY_PRIMED|SUM_STAGE|FIRST_MARKERS|VERIFY_FAILED|HOP )' "$OUT/engine.log" || true
if [[ $rc == 0 ]]; then cat "$OUT/direct.json"; fi
exit "$rc"
```

回传 `dsv41-910-a2-R<新轮号>-06zn.txt`，附版本、退出码、上述筛选行，成功附 direct.json。SUM_STAGE 末列为启动 torchrun 以来的秒数。失败请记录最后完成的阶段和错误类型，勿推测卡死点。仅给脱敏摘要，不发路径、原始日志或设备及进程标识。

---

## 已结束 · A2 06ZM 八路图重放诊断，内网 A3 继续暂停

06ZL 已收。单次 T6 只有 30,720 个元素，上轮差异量指向后续整图校验。请用干净最新 main、原 06Z 镜像及原八路顺序，仅在已获授权且空闲时执行以下一次零权重探针。保留空载启动和逐位门限，将轮询上限从 60,000 调到引擎使用的 1,200,000。仅编译一个库，不启动整模，不改系统策略。完成或首错后回传待命，缺资源只报阻塞。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zm-r$ROUND"
test ! -e "$OUT"
rc=0
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" --prime-entry --graph-poll \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" || rc=$?
printf 'exit=%d\n' "$rc"
grep -E '^(MAPPINGS_READY|ENTRY_PRIMED|FIRST_MARKERS|VERIFY_FAILED|HOP )' "$OUT/engine.log" || true
if [[ $rc == 0 ]]; then cat "$OUT/direct.json"; fi
exit "$rc"
```

回传 `dsv41-910-a2-R<新轮号>-06zm.txt`，写版本、退出码、筛选行，成功附 direct.json。保留 VERIFY_FAILED，stage 为 first、second、graph 或 timing。timeout_lanes 是留有错误的分块总数，min_last_gen 和 max_last_gen 统计各分块最后一次超时代号的范围。出现超时或数值不一致均不报成绩。仅发脱敏摘要，勿发主机、设备号、进程号、IPC 信息、路径或原始日志。

---

## 已结束 · A2 06ZL 八路通信首次启动诊断，内网 A3 继续暂停

A2 主代理请执行一次 06ZL，完成或首错后回报并待命。06ZK 已完成映射，首轮部分分块等待超时，没有有效时延。本轮在首轮通信前让每路本地空载启动同一个核，预先解析首轮参数，流同步并做 CPU 屏障。保留 60,000 次轮询上限、进程白名单、相邻 BF16 树和完整逐位检查。只验证首次启动对齐，不切换整模路径。

使用干净的最新 main、06Z 的镜像和八路顺序。仅在原八路获授权且空闲时运行。零权重，编译一个小库，不启动 vLLM，不调整系统、容器策略或驱动。任务已执行则不重跑。若缺资源，仅回报阻塞。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zl-r$ROUND"
test ! -e "$OUT"
rc=0
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" --prime-entry \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" || rc=$?
printf 'exit=%d\n' "$rc"
grep -E '^(MAPPINGS_READY|ENTRY_PRIMED|FIRST_MARKERS|HOP )' "$OUT/engine.log" || true
if [[ $rc == 0 ]]; then cat "$OUT/direct.json"; fi
exit "$rc"
```

回传 `dsv41-910-a2-R<新轮号>-06zl.txt`，写版本、退出码、上述筛选行，成功附 direct.json。若失败，给首错阶段、错误类型和错误码。首轮超时时，在各路流完成后只读本进程接收区。若出现 FIRST_MARKERS，原样保留统计。ready_after_wait 表示超时后已可见的标记数，missing_after_sync 表示同步后仍缺失的标记数。任何超时都使计时无效。不要上传主机、设备号、进程号、IPC 信息、路径或原始日志。

---

## 已结束 · 06ZK 映射成功，首轮超时

06ZJ 已收到。ACL 头文件定义 207000 为功能不支持。仅在直连 HCCS 且可选链路选择器返回此值时使用默认链路。保留发送进程白名单和全部校验。请只执行本次修正后的 06ZK，回传时附 NATIVE_HCCS_DEFAULT 出现次数，仍失败则停在首错并待命。原镜像、原顺序、无权重。

先同步到干净的最新 main。仅在原八路仍获授权且全部空闲时执行。脚本使用进程白名单和设备间内存共享，限同机独占测试，遇不支持、超时或校验差异立即停止。不更改权限、系统、驱动、容器策略或宿主 HCCL 环境。任务已执行时不重复。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zk-r$ROUND"
test ! -e "$OUT"
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}"
```

回传 `dsv41-910-a2-R<新轮号>-06zk.txt`，包括版本、退出状态及 direct.json 全文。每项为同形状连续 88 次求和的单次微秒数，不换算成整模收益。若失败仅回传编译、映射、首轮、重放中的失败阶段，首错类型和错误码，若校验失败给出最大差异元素数与超时数。禁止上传 IPC 描述符、进程号、主机、设备号、路径或日志。

---

## 已结束 · 06ZJ 映射阶段不支持链路选择器

06ZI 已收到，两种形状各五组输入均与相邻两两 BF16 规约一致。请 A2 主代理只做一次 06ZJ，完成后待命。使用原八路与 06Z 镜像。只编译一个 Ascend C 小库，零模型、零权重，不启动 vLLM。每个 Vector 块发送一段数据，接收端按 06ZI 的顺序求和。比较 16 和 20 个 Vector 块。

先同步到干净的最新 main。仅在原八路仍获授权且全部空闲时执行。脚本使用进程白名单和设备间内存共享，限同机独占测试，遇不支持、超时或校验差异立即停止。不更改权限、系统、驱动、容器策略或宿主 HCCL 环境。任务已执行时不重复。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zj-r$ROUND"
test ! -e "$OUT"
python3 -B probes/engine8/direct_sum/launch.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}"
```

回传 `dsv41-910-a2-R<新轮号>-06zj.txt`，包括版本、退出状态及 direct.json 全文。每项为同形状连续 88 次求和的单次微秒数，不换算成整模收益。若失败仅回传编译、映射、首轮、重放中的失败阶段，首错类型和错误码，若校验失败给出最大差异元素数与超时数。禁止上传 IPC 描述符、进程号、主机、设备号、路径或日志。

---

## 已完成 · A2 06ZI 八路确定性 BF16 规约顺序

A2 主代理恢复一次短测。只做 06ZI，完成后待命。复用 06Z 的镜像与八路顺序，零权重、无编译。仅在原八路仍获授权且全部空闲时执行，缺资源或失败就回报当前阶段，不重试旧任务。不要修改系统、镜像、宿主环境或切换到 AIV。

拉取干净的最新 main，在项目根目录执行。REF 为 06Z 含 plan.json 的结果根目录。工作进程在确定性原生 HCCL 下分别捕获 T6 和 T5。每种形状验证两种尺度的消去法输入和三组随机输入，各回放两次。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
git rev-parse --short HEAD
OUT="$PWD/runs/06zi-r$ROUND"
test ! -e "$OUT"
python3 -B probes/engine8/ep_scale/sum_order.py --reference "$REF" \
    --output "$OUT" --devices "$DEVICES" \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}"
```

回传 `dsv41-910-a2-R<新轮号>-06zi.txt`，包括版本、退出状态及 order.json 全文。逐形状检查 equal、replay_max 以及五组 adjacent 差异数。差异非零也按原数回报，不跳过、不重测。零差异仅表明本批输入与相邻 rank 两两求和且每级舍入 BF16 相符，不代表任意输入或完整引擎等价。若失败仅回传首错和阶段。不要附主机、设备号、路径、单路文件和原始日志。

---

## 已结束 · A2 06ZH 暂停回执已收

06ZH 已收到。06ZF 两组贪心 canary 在第 14 个 token 首次分歧，两个温度 1 请求和五条 prepare 记录跨组均未匹配。AIV 暂不推广，保留确定性原生规约。两组主机状态不同，不能据此给出 AIV 的整模加速比。以下为历史记录，无需重跑。

---

## 已结束 · A2 06ZH 离线定位首处分歧

06ZG 已收。canary 的完整输出字段是 `output_sha256`，逐步摘要是 `prefix_sha256`，仅 prepare 使用 `sha256`。请用当前 main 下的小工具读取既有的 06ZF 两个目录。不启动容器、模型或 NPU，不重跑 06Z，不改 HCCL。内网 A3 继续暂停。

将 REF 和 AIV 分别设为 06ZF 默认组与 AIV 组含 canary.json 的目录，在仓库根运行一次并回传脱敏 JSON。若缺字段或工作负载不一致，仅回传短错误原因、canary 字段名和各文件记录数。回传后待命，勿重跑历史任务。

```bash
python3 -B deploy/ascend/pair_outputs.py "${REF:?06ZF reference}" "${AIV:?06ZF AIV}"
```

first_different_token 从 1 计数，指贪心 canary，不能代替温度 1 的逐步比对。prepare 未存输入摘要，仅能按模式、长度、采样配置配对。

---

## 已结束 · A2 06ZG 只读核对两次引擎的输出

06ZF 已收。两组主机状态不同，prepare 的摘要 0/5 相同，先排除比对方法和工作负载差异。**仅分析已有 06Z 和 06ZF 的两组文件，不启动容器、模型和 NPU，不切换 HCCL。** 内网 A3 不参与。已执行就待命。

1. 用 06ZF 的 ref 对 aiv、ref 对 06Z，分别确认三组的实际 revision、镜像 ID、checkpoint、ep_prefetch 子库、prepare_overlay、种子、温度、长度及八路顺序。仅报是否相同、差异字段、版本和散列前缀。确认进程和各 worker 实际 HCCL 环境，不能只看启动参数。
2. 按 06ZA 方法分别核对 canary.json、requests.jsonl、prepare.jsonl。列各组 canary 哈希前缀及跨组首个不同 token 的位置（若文件未存 token 则注明）。对 prepare 每一条列出 mode、seed、prompt、temperature、输入摘要前缀和输出摘要前缀、接受计数、有效步数和步时均值。区分缺失字段和不匹配。检查每个组内部单独的 greedy 和 off/single 是否完全一致。
3. 对 06ZF 两组按 prepare.jsonl 原始每步数据复算 single 的 n、min、P50、P95、max 和最高两步占总时间比例，列慢步是否集中于单个 seed。汇总 worker_launch 中与慢态同现的指标。先不推断原因。
4. 回传 `dsv41-910-a2-R<新轮号>-06zg.txt`。缺项注明，禁止附原始路径、设备及节点编号、主机名、模型输出或完整日志。随后待命。

---

## 已完成 · A2 06ZF 八路确定性 AIV 整模配对

06ZE 已收到。A2 的 BF16 抽样对照在确定性开启时一致。A3 上相同实验两种结果不同，内网 A3 继续待命。**A2 主代理只做一对 L128 dummy**，在原八路仍获授权、全部空闲、沿用 06Z 镜像与元数据且有时间跑完两组时执行。依次运行 AIV 候选和新鲜默认对照，禁止并发使用同一组设备。已执行、资源不满足或任何一步失败即停，不重复跑。不要修改系统、镜像或宿主 HCCL 环境。仅编译两组相同的小型 EP 插件。

在干净的最新 main 根目录执行。两组均保留 deterministic，AIV 只对自己的容器生效。

```bash
set -euo pipefail
umask 077
: "${IMG:?06Z image}" "${MODEL_DIR:?06Z metadata}" "${NODES:?06Z placement}" "${DEVICES:?06Z order}" "${ROUND:?new round}"
DOCKER_BIN=${DOCKER_BIN:-docker}
ID=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$IMG")
OUT="$PWD/runs/06zf-r$ROUND"
test ! -e "$OUT"
git rev-parse --short HEAD
flags=(--soc a2 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
       --devices "$DEVICES" --image "$ID" --model "$MODEL_DIR" --weights dummy --profiles fast-qb-wo-tail-ep
       --engram-nodes "$NODES" --kernel-cores 20 --hccl-mode deterministic --sum-method native
       --draft graph --context 8192 --memory 0.90 --lengths 128 --tokens 128 --repeat 2
       --temperature 1 --seed 77 --triton-cache --prepare-t6 single --prepare-cpu --worker-launch
       --ep-prefetch stagger20 --ep-shared-d84 --timeout 960)
for arm in aiv ref; do
    extra=()
    if [[ $arm == aiv ]]; then extra=(--ep-aiv); fi
    ./bench8.sh plan "${flags[@]}" "${extra[@]}" >/dev/null
    ./bench8.sh run "${flags[@]}" "${extra[@]}" --output "$OUT/$arm"
done
```

回传 `dsv41-910-a2-R<新轮号>-06zf.txt`，给出版本与退出状态，两个 summary 的 hccl_env，确认两侧确定性为 true 且仅候选请求 AIV。核对模型元数据、镜像和插件散列。沿用 06ZA 的逐项核对方法，报告两组 canary、requests、prepare 的摘要、计数及步数一致数和首处分歧，返还 single 与 off 的均值、P95、各 seed 均值、接受长度和最慢路 inputs/metadata/lookup 的 wall 与 CPU 时间。主机状态不同时保留观测，勿宣称已验证增益。失败只报首错和完成阶段。勿带主机、设备编号、原始路径或日志。随后待命。

---

## 已完成 · A2 06ZE 确定性开启时的小规约复核

06ZD 已收。上一步短图不代表跨 rank 浮点一致性。继续仅在已授权且空闲的原八路验证，保持 HCCL_DETERMINISTIC=true，使用 06Z 参考目录。**只运行一次下面的脚本**，4 次独立短进程依次请求默认、AIV、AIV、默认。没有模型、编译或系统设置变化。限 480 秒。确认最新 main，若已做 06ZE 就待命。内网 A3 不参与。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06ZB devices}" "${ROUND:?new round}"
git rev-parse --short HEAD
python3 -B probes/engine8/ep_scale/precision.py --reference "$REF" \
    --output "$PWD/runs/06ze-r$ROUND" --devices "$DEVICES" \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}"
```

回传 `dsv41-910-a2-R<新轮号>-06ze.txt`，说明实际提交、退出状态和 precision.json 全部数值。若失败只报告首错和完成阶段。禁止关闭确定性或忽略一致性检查，不携带主机、设备编号、原路径或日志。之后待命。

---

## 已完成 · A2 06ZD 同步代码再补一次 AIV（不重复）

06ZC 回执显示运行目录仍在 `3c275e2`。任务和 `--aiv` 同一提交 `02d3e7c` 发布。请先将执行目录同步到干净的最新 main，**在同一目录核对版本、脚本和选项**。任一步失败就停止，勿重复 inherit、勿改脚本或变更运行环境。设备及软件条件沿用 06ZB，限原八路空闲且仍获授权。若已通过 06ZD 则待命，内网 A3 不参与。

```bash
set -euo pipefail
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06ZB devices}" "${ROUND:?new round}"
git rev-parse --short HEAD
git merge-base --is-ancestor 02d3e7c HEAD
script=probes/engine8/ep_scale/launch.py
echo "b30e9d71c10be528209a324d8ba02d79b19aefb77c1acefce8169be1d5ee9522  $script" | sha256sum -c -
python3 -B "$script" --help | grep -- --aiv
python3 -B "$script" --reference "$REF" --output "$PWD/runs/06zd-r$ROUND" \
    --devices "$DEVICES" --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" --aiv
```

只回传 `dsv41-910-a2-R<新轮号>-06zd.txt`，给出实际提交、散列检查、首错或完整 scale.json，以及 AIV 是否出现不支持或回退告警。单次限 300 秒，保留确定性。不要提供系统路径、主机设备标识或原始日志。完成后待命。

---

## 已结束 · A2 06ZC 归约执行模式对照（不重复）

06ZB 已收。沿用 06ZB 的八路、原顺序、镜像和负载，仅在有授权且设备空闲时执行。A2 主代理先跑一次 `--aiv`，成功后回到原环境复测一次。无整模、无编译。两轮共用 06Z 的参考目录。每次 300 秒上限，任一失败即停。已做则不重复，内网 A3 不参与。

```bash
set -eu
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06ZB devices}" "${ROUND:?new round}"
for mode in aiv inherit; do
    extra=()
    if [ "$mode" = aiv ]; then extra=(--aiv); fi
    python3 -B probes/engine8/ep_scale/launch.py --reference "$REF" \
        --output "$PWD/runs/06zc-r$ROUND-$mode" --devices "$DEVICES" \
        --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}" "${extra[@]}"
done
```

两轮均保留 `HCCL_DETERMINISTIC=true`。只通过容器环境请求 AIV，未证明底层一定采纳。若不支持、数值不一致或报错，请留首次错误类型和阶段，勿关闭确定性或跳过检查。回传 `dsv41-910-a2-R<新轮号>-06zc.txt`，给两轮 scale.json（如有）及有无降级警告，不带原始日志、绝对路径、主机和设备号。完成后待命。

---

## 已完成 · A2 06ZB 同一八路的短图回放（不重复）

06ZA 已收，保留 06Z 数据，不再跑整模。**只做一次零模型回放**。沿用 06Z 获准且空闲的八路、原设备顺序、同一台机器与现成镜像。没有八路授权、设备忙或缺少产物即停止并说明。内网 A3 不参与。已做 06ZB 则不重复。

在干净 main，从仓库根目录执行。令 REF 为 06Z 的结果根目录，包含 plan.json 和 ep-prefetch/。使用 06Z 原库，免编译，单组上限 300 秒。无需指定模型。不要调整系统、容器安全设置或 HCCL 环境。

```bash
set -eu
umask 077
: "${REF:?06Z result root}" "${DEVICES:?06Z device order}" "${ROUND:?new round}"
python3 -B probes/engine8/ep_scale/launch.py --reference "$REF" \
    --output "$PWD/runs/06zb-r$ROUND" --devices "$DEVICES" \
    --runtime "${RUNTIME:-auto}" --docker "${DOCKER_BIN:-docker}"
```

回传 `dsv41-910-a2-R<新轮号>-06zb.txt` 中的 scale.json 数值和脚本退出状态。失败仅报阶段、首错和类型，之后待命。不要附主机或设备编号、绝对路径或原始日志。若前面日志一度有警告，保留错误和实际检查结果的区别。该回放只测 W4A8 专家链和 88 次小规约，不推算整模加速比。

---

## 已完成 · A2 06ZA 只读核对两次旧测量（不重复）

06Z 已收。两轮主机状态不同，不能从整步差值推算预取效果。**A2 主代理只读取 06Y、06Z 的存量文件，不占设备、不构建、不重跑。** 内网 A3 已结束。已回传 06ZA 就保持待命。

1. 对比两组 `fast-qb-wo-tail-ep` 下的 `canary.json`、`requests.jsonl` 和 `prepare.jsonl`。逐文件报告总条数。按文件、请求序号、mode、prompt、seed、tokens、temperature 对齐，分别统计输出摘要（output_sha256 或 sha256）、counters、步数（details 各 rank 的 rows 长度或 step_ms 长度）一致数。无步数的检查行只比较已有字段。列第一处不符的模式与字段。另报 prepare.json 中 same_output 和 same_counters 的实际值。
2. 从两轮 `prepare-cpu.jsonl` 逐请求找出同一路四段 wall_us 之和最大的逻辑 rank，列出该路 inputs、tables、metadata、engram 的 wall_us 和 cpu_us、缺页数及上下文切换。比较最慢路与该请求的八路中位数。分开报告两轮、off 和 single。核对最慢路是否相同、是否集中在 inputs，以及长尾更多落在运行 CPU 还是线程等待。不要把独立诊断相位与正式请求直接相减。
3. 从 06Z 结果根目录的 plan.json 读取 ep_prefetch.library_sha256、d84_libraries 前缀。若缺失，只在同一结果目录确认编译日志的首个散列和产物散列是否吻合。检查 inspection.json 各 rank 的 stream_ep.target、draft 中 validated、seen、captured 分别是否为 40、3。
4. 回传 `dsv41-910-a2-R<新轮号>-06za.txt`，缺项注明即可。不要回传具体主机、设备和节点编号、绝对路径、输出内容或完整日志。之后待命。

---

## 已完成 · A2 06Z 八路路由预取与共享投影（不重复）

06Y 已收。该会话 single 均值 17.18 ms，P95 24.81 ms。先在同一配置下测 20 核候选，记录主机状态。**A2 主代理只执行一次，完成即待命**。此前做过 06Z 则不因文档更新重跑。内网 A3 无任务。

确认 06Y 八路仍获授权且空闲，拉取干净 main，沿用 06Y 的镜像、元数据、放置顺序、缓存和运行时。只在离线无设备容器内单独编译候选库，编译限时 180 秒。原镜像不变。只跑一次 dummy，保留计时后诊断，无 profiler、真实权重加载或系统调整。有冲突、超时、校验失败即停，报阶段与首错，不自行重跑。候选使用 T6 路由 W1 18 块、W2 20 块，共享上、下投影各 2 块。W2 和共享下投影可能竞争资源。

```bash
set -euo pipefail
umask 077
: "${IMG:?06V 组装镜像}" "${MODEL_DIR:?06V 元数据}" "${NODES:?原放置}" "${DEVICES:?原八路}" "${ROUND:?新轮号}"
DOCKER_BIN=${DOCKER_BIN:-docker}
ID=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$IMG")
OUT="$PWD/runs/06z-r$ROUND"
test ! -e "$OUT"
flags=(--soc a2 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
       --devices "$DEVICES" --image "$ID" --model "$MODEL_DIR" --weights dummy --profiles fast-qb-wo-tail-ep
       --engram-nodes "$NODES" --kernel-cores 20 --hccl-mode deterministic --sum-method native
       --draft graph --context 8192 --memory 0.90 --lengths 128 --tokens 128 --repeat 2
       --temperature 1 --seed 77 --triton-cache --prepare-t6 single --prepare-cpu --worker-launch
       --ep-prefetch stagger20 --ep-shared-d84 --timeout 960)
./bench8.sh plan "${flags[@]}" >/dev/null
./bench8.sh run "${flags[@]}" --output "$OUT"
```

回传 `dsv41-910-a2-R<新轮号>-06z.txt`，保留以下摘要，缺项请标记。

1. 版本、与 06Y 的镜像及工作负载是否相同、编译耗时、`plan.json` 中 `ep_prefetch.plan` 和库散列前缀、八路 `BOOT_S`。确认每路主干和草稿 EP 覆盖 40 与 3，`canary.json` 中每路 `details[].hooks.share8.d84_t6` 均为 40。
2. `prepare.json` 的 off 与 single 各报 mean、P95、norm4661、接受长度、两种子步时、greedy 的 63×8 检查。同一进程核对 off 和 single 输出与计数。再与已存 06Y 对齐 `canary.json`、`requests.jsonl`、`prepare.jsonl` 相同请求的输出摘要、接受计数和步数，报告相符条数。未对齐时仅报观测值。
3. 诊断沿用 06Y。报告 `prepare-cpu.jsonl` 每请求同一 rank 内四段之和的最大值和最慢 rank 分段。报告 `launch.json` 八路 eager24、graph24 的 wall 与 drain P50/P95，简述有无慢态复发。分开报告诊断与正式计时。不要回传主机、设备与节点编号、绝对路径或原始日志。

---

## 已完成 · A2 06Y 同一进程复核提交开销（不重复）

06X 已收。新进程没有复现 06V 中单个 rank 的长时间空窗。回放入队快，但同步耗时长。需在同一个模型进程内核查。**只需一次 dummy 引擎启动**，不编译新算子、不启 profiler、不重建、不改系统设置。内网 A3 继续待命。

**A2 主代理** 确认 06V 八路仍获授权且空闲，按原顺序、节点、镜像、元数据、缓存和容器运行时执行；有冲突或不满足即报告。仅增加计时后 CPU 诊断及每个 worker 里的原 06X 小测。后者在所有请求之后运行，同一批进程，无跨卡操作。控制台结果和计时文件先落盘，探针失败也不要重复引擎。

```bash
set -euo pipefail
umask 077
: "${IMG:?06V 组装镜像}" "${MODEL_DIR:?06V 元数据}" "${NODES:?原放置}" "${DEVICES:?原八路}" "${ROUND:?新轮号}"
DOCKER_BIN=${DOCKER_BIN:-docker}
ID=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$IMG")
OUT="$PWD/runs/06y-r$ROUND"
test ! -e "$OUT"
flags=(--soc a2 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
       --devices "$DEVICES" --image "$ID" --model "$MODEL_DIR" --weights dummy --profiles fast-qb-wo-tail-ep
       --engram-nodes "$NODES" --kernel-cores 20 --hccl-mode deterministic --sum-method native
       --draft graph --context 8192 --memory 0.90 --lengths 128 --tokens 128 --repeat 2
       --temperature 1 --seed 77 --triton-cache --prepare-t6 single --prepare-cpu --worker-launch --timeout 960)
./bench8.sh plan "${flags[@]}" >/dev/null
./bench8.sh run "${flags[@]}" --output "$OUT"
```

回传 `dsv41-910-a2-R<新轮号>-06y.txt`。按以下顺序报告，只有既有数据不足时再标明缺失，不自行重跑。

1. `BOOT_S` 八项、`prepare.json` 两组步时和 P95、greedy、同种子的输出与接受统计是否相符。说明当前是正常还是慢会话。
2. 从 `prepare-cpu.jsonl` 的四个独立诊断请求中，逐请求分别给出 inputs / tables / metadata / engram 四段在同一个 rank 内的 wall_us 总和，再列 8 路总和。指出最慢一条的四段 wall_us、cpu_us、缺页和上下文切换。勿将各段跨 rank 最大值相加。
3. `launch.json` 报八路 eager24 和 graph24 的 wall / enqueue / drain / thread_cpu 各自 P50、P95（µs），与 06X 对照是否有同一慢路。排空含设备执行及同步，不能直接归因于某种传输。
4. 若超时或异常，只报最后阶段、首错类型与已产出的部分数据。内网 A3 不参与。勿回传主机、设备与节点编号、绝对路径和原始日志。之后待命。

---

## 已完成 · A2 06X 无模型的八路提交对照（不重复）

06W 已收。两个边界 80 和 87 分别在 T6→T5 和 T5→下一次 T6 的嵌入归约前。慢态 trace 在一个逻辑 rank 上出现约 100 ms 的不可见时间，其余七路在通信中等待。单看 trace 不能排除采集扰动，也不能证明是 PCIe 或 NUMA。

**A2 主代理** 只有原八路仍获授权且空闲时，复用 06V 顺序运行一次下列快测。只做微测，禁用 profiler，不加载模型或真实权重，不启动整模，不改系统配置。内网 A3 继续待命，勿重启。使用原先能跑 host-path 的 v0.35 openEuler 基础镜像和容器运行时，缺资源或失败就反馈具体阻断。无需重建组装镜像。

```bash
set -euo pipefail
umask 077
: "${DEVICES:?原八路顺序}" "${ROUND:?新轮号}"
OUT="$PWD/runs/06x-r$ROUND"
test ! -e "$OUT"
env -u MODEL_DIR ./bench8.sh quick-check --soc a2 --version 0.35 --offline \
    --docker "${DOCKER_BIN:-docker}" --runtime "${RUNTIME:-auto}" --devices "$DEVICES" \
    --host-path --launch-probe --timeout 420 --output "$OUT"
```

每路先做原 host-path 小测，再交替执行 24 次设备加法和一次包含同样 24 个加法的图回放。该部分没有通信、模型、Engram、事件打点和计时内的数据拷贝。各自 32 次，逐次校验结果。两段间设备状态可能发生变化，不能把探针对比直接外推到整步。

回传一份 `dsv41-910-a2-R<新轮号>-06x.txt`。从 `launch.json` 摘录八个逻辑 rank 的 eager24 和 graph24 各自 wall / enqueue / drain / thread_cpu 的 P50、P95（单位 µs），从 `quick.json` 摘录 submit2m、graph2m、local2m、uva_pair、wall_hbm、wall_uva 的八路 P50。对照逻辑 rank 1 和其余路中位数，并标明现时最慢路。禁止回传原始路径、机器标识、设备及节点编号。完成后待命。

---

## 已完成 · A2 06W 只读复核 06V（不重复）

已收 06V。**本次只处理已有数据**，不加载模型，不启动设备、采集、重编或新测试，不重试旧轮。内网 A3 继续停机待命，不拉起子代理。下文的单独开发机优化无需内网执行。

**A2 主代理** 在 06V 已完成的 `fast-qb-wo-tail-ep` 目录上执行一次。目标是确认独立 trace 的长间隔发生在 T6/T5 的哪一端，并核对正式计时的抖动及输出。不要把 96 ms 的 other 预先归为请求间隔、主机、通信或模型开销。对照 06R 的启动日志即可，不重跑。只读挂载，使用原有组装镜像，不挂设备、权重或网络。

```bash
set -euo pipefail
: "${GROUP:?06V 已完成的 profile 目录绝对路径}" "${IMG:?06V 组装镜像}"
DOCKER_BIN=${DOCKER_BIN:-docker}
ID=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$IMG")
"$DOCKER_BIN" run --rm --network=none -i -v "$GROUP:/group:ro" \
    -v "$PWD/deploy/ascend:/analysis:ro" --entrypoint python3 "$ID" -B - <<'PY'
import json, sys
from pathlib import Path
from statistics import mean, median
sys.path.insert(0,'/analysis')
import profile_gaps
p=Path('/group')
r=json.loads((p/'prepare.json').read_text())
v=r['lengths']['128']
print('pairs',v.get('same_output'),v.get('same_counters'),v.get('paired_ms_saved'))
for line in (p/'prepare.jsonl').read_text().splitlines():
    x=json.loads(line)
    a=x.get('step_ms',[])
    if a:
        print(x['mode'],x['seed'],len(a),'mean/median/max',*[round(f(a),2) for f in (mean,median,max)],
              'by step',[round(z,1) for z in a])
for mode,sub in [('off',''),('single','prepare-trace')]:
    rows=profile_gaps.read(p/sub/'operators/128',edges=True)
    print(mode,'ranks',len(rows))
    for rank,r in rows.items():
        m=r['interior_mean']
        print(rank,'window/p50/visible/uncovered/maxhole/uva/hcom',
              *[round(x,2) for x in (m['window_ms'],r['interior_p50_ms'],m['visible_ms'],m['uncovered_ms'],
                                     r['interior_max_gap_ms'],m['uva_ms'],m['hcom_ms'])])
    for edge in ('80','87'):
        x=[r['before_reduce'][edge] for r in rows.values()]
        print(edge,'width/holes/median_holes',[round(mean(y[k] for y in x),3) for k in
            ('window_ms','uncovered_ms','p50_uncovered_ms')])
        print('top',[(a['before'][:72],a['after'][:72],round(a['ms_per_window'],2))
                    for a in max(x,key=lambda t:t['uncovered_ms'])['top_gaps'][:3]])
PY
```

请回传一份 `dsv41-910-a2-R<新轮号>-06w.txt`。汇总以上数值和 `boot_timeline.py` 的 06R→06V 最慢两段。仅用逻辑 rank，不传主机、路径及原始日志。若有已存 06R 的 CPU 或事件诊断，可附上 single 慢阶段。任一阶段缺失或失败只回已得到的部分与错误类别，之后待命。注意正式步时和独立 trace 的时长不能相减。FFN 等待已经与慢 rank 的计算重叠，单凭最慢 rank 轮换不能判定为主机访问异常。

---

## 已完成 · A2 06V 限时八路 FFN 诊断（不重复）

**同一项任务只执行一次。** 本次仅改进离线解析。在跑或已完成 06V 的不重启、不重新测量。新解析器会在 `prepare-trace/operators/128/ep_skew.json` 自动生成统计，可直接读取。旧版按下方方式离线读取。

**A3 收尾回执已收到。** 不再拉起子代理、设备作业或离线分析，不重复收尾。保留原数据和管理员跟进事项。

**A2 主代理** 已收 06U。两轮导入和文件读取没有复现慢态。当前仅在原测试八路仍获授权且空闲时执行一次 06V，其余情况报阻断。复用 06R native 的组装镜像、配置、拓扑及 Engram 放置。切到 `single` 与 `off` 两组，取消第三组，主请求缩短为 128 输出，保留独立 96 输出的两次采集。已加入启动阶段时间，按只读挂载生效。无需重编、重建、真实权重或系统调整。若有任务冲突或剩余磁盘不足以采集 16 份 rank 数据就暂缓。

```bash
set -euo pipefail
umask 077
: "${IMG:?06R native 原组装镜像}" "${MODEL_DIR:?1214 元数据}" "${NODES:?原放置}" "${DEVICES:?原八路}" "${ROUND:?新轮号}"
DOCKER_BIN=${DOCKER_BIN:-docker}
ID=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "$IMG")
OUT="$PWD/runs/06v-r$ROUND"
test ! -e "$OUT"
profile=fast-qb-wo-tail-ep
flags=(--soc a2 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
       --devices "$DEVICES" --image "$ID" --model "$MODEL_DIR" --weights dummy --profiles "$profile"
       --engram-nodes "$NODES" --kernel-cores 20 --hccl-mode deterministic --sum-method native
       --draft graph --context 8192 --memory 0.90 --lengths 128 --tokens 128 --repeat 2
       --temperature 1 --seed 77 --triton-cache --prepare-t6 single --rank-trace --prepare-trace --timeout 960)
./bench8.sh plan "${flags[@]}" >/dev/null
./bench8.sh run "${flags[@]}" --output "$OUT"
trace="$OUT/$profile/prepare-trace/operators/128"
if test -s "$trace/ep_skew.json"; then
  cat "$trace/ep_skew.json"
else
  "$DOCKER_BIN" run --rm --network=none --entrypoint python3 \
    -v "$trace:/trace:ro" -v "$PWD/deploy/ascend:/analysis:ro" "$ID" -B /analysis/ep_skew.py /trace
fi
```

- 只在本次启动完成后采集，禁止延长超时或自动重试。若启动明显偏慢，可先发一条中间状态。不准中断无关进程。若离线 CSV 权限不足，保留原始文件，用同一镜像、无设备、禁网络、只读挂载本次采集目录和 `deploy/ascend`，以 Python 执行同一分析脚本，勿修改权限。
- 回传 `dsv41-910-a2-R<新轮号>-06v.txt`。给出 `BOOT_S` 八段累计秒数、两组正式步时与 P95、配对和所有 rank 覆盖状态，以及 single 的 `ep_skew.py` 输出、`ranks.json` 中 target_ffn 区间与分散度。该分散度与归约等待有重叠，不能相加。短请求仅作诊断，禁止跨数据集宣称收益。
- 任一环节失败只回最后完成的里程碑及首错类别，并对照 06R 执行 `boot_timeline.py`。没有 `Warmup complete` 只能确认 canary 未完成，需根据 `BOOT_S canary_begin` 判断是否进入首个请求。保留全部数据，回传不含原始路径、设备号与日志，之后待命。

---

## 已完成 · 06U 无设备启动检查（不重复）

**A2 主代理** 已收到 06T。首条日志到加载开始多出 1026 秒，实际图捕获时差很小。先排查 CPU 执行、调度与文件读取。只用原 06R 组装镜像运行下方两次短命令，不挂设备、不挂权重、不做初始化、不改运行时或机器设置。确认本次环境可运行无设备的普通容器。若不满足就停止并回报，不使用额外权限。

```bash
set -eu
DOCKER_BIN=${DOCKER_BIN:-docker}
id=$("$DOCKER_BIN" image inspect --format '{{.Id}}' "${IMG:?06R 本地镜像}")
for pass in 1 2; do
  name="dsv41-boot-$$-$pass"
  echo "pass $pass"
  timeout -k 5 75 "$DOCKER_BIN" run --rm --network=none --name "$name" \
    --entrypoint python3 -i "$id" -Bu - <deploy/ascend/boot_cpu.py || {
      "$DOCKER_BIN" stop -t 5 "$name" 2>/dev/null || true
      break
    }
done
```

只回传 `dsv41-910-a2-R<新轮号>-06u.txt`，首行 A2 与轮号。附两轮探针的 JSON 行和是否超时。若失败只报阶段与异常类型。禁止回传原日志和机器标识。程序固定抽样读取至多 512 个包文件，两轮不清缓存。每项均报告墙钟和进程 CPU 秒、缺页、磁盘读取字节、上下文切换及可读的限流计数。小探针用于排查当前环境，无法追溯证明历史原因。完成后待命，不启动整模。

---

## 已完成 · 06T 对齐两次启动时间（不重复）

**A2 主代理** 已确认 06S 没有进入采集。请拉取本次更新，在主机上用已完成的 06R 原生求和组和 06S 超时组做一次离线对照。无需设备、容器、构建、模型权重或原始 trace。保持设备空闲，不重跑 06S。

将 `REF`、`TRIAL` 分别设为两次的 `fast-qb-wo-tail-ep` 目录（含 `engine.log`）。只读分析约需一秒。

```bash
set -eu
test -f "${REF:?06R native}/engine.log"
test -f "${TRIAL:?06S}/engine.log"
python3 -B deploy/ascend/boot_timeline.py "$REF" "$TRIAL"
```

1. 将输出 JSON 原样放在一次脱敏文字回执 `dsv41-910-a2-R<新轮号>-06t.txt` 中，首行写 A2、轮号与 06T。只允许聚合字段。若缺一方目录，使用另一方同时作为两项参数并注明缺失，忽略对比值。
2. 补充两次的组装镜像 ID、模型元数据摘要、Triton 卷、内存放置是否相同，各写相同、不同或未知。仅报告成功组 `done.json` 的 `loaded_s`，不复制路径、编号、配置、日志原文或标识符。
3. 给出 `common_intervals` 中额外耗时最多的两段。日志计时从第一条可解析时间戳起算，精度为秒。区间可跨多项工作，缺失项保留未知。旧版无 `BOOT_S` 时为空属正常。注意 `inspection.json` 写在 LLM 初始化及安装 RPC 返回之后，无法仅凭它确定首个贪心请求是否开始。收件后待命。

---

## 已完成 · 06S 超时只读检查（不重复）

已收到回报。以下内容仅为历史记录。

- 检查模型组目录而非 check 目录。列出 `inspection.json`、`canary.json`、`requests.jsonl`、`prepare.jsonl`、`prepare.json`、`operators`、`prepare-trace` 的存在性。若有计时记录，只报条数。给出 inspection 落盘相对启动及超时各相隔多少秒，时间来源不可信时写未知。
- 核对已有日志在进程退出之前，最后一条正常进度、最早异常、各自相对启动秒数，可用的 worker 等待位置和原因类别。区分初始化、首条贪心、普通请求、交错对照、实际 profiler 启动。若没有证据不得给出推测耗时。记录是否出现 `Warmup complete`、`Measured`、`PREPARE_REQUEST`、`Starting separate NPU profile`。
- 代码在 LLM 初始化与 worker 检查返回后才写 inspection，随后执行校验、取 tokenizer、生成首条贪心，写 canary。之后才进入普通计时和交错对照，最后启动 profiler。仅凭 1800 秒超时无法归因于采集。没有完整 trace 就不执行间隔分解。
- 仅回一次脱敏摘要 `dsv41-910-a2-R<新轮号>-06s-status.txt`。首行注明 A2 和轮号。勿附路径、设备编号、命令或日志原文。

---

## 历史记录 · 06S / 07D 原始采集命令（禁止据此重跑）

A2 主代理执行 06S，A3 子代理执行 07D。两端各一次短输入 dummy，目标是把主干按注意力、专家和两次归约之间的等待拆开。已有基线无需重跑。优先复用同条件同配置的现有完整 trace。只有获准使用原专用测试环境、资源全部空闲且已有镜像支持采集时才新采。检查剩余空间能容纳三个独立请求各八个 rank，空间不足或授权、隔离有疑问就只报阻断。禁止修改容器或系统安全配置、额外放宽权限、重启服务、重建镜像、加载真实权重、接触生产实例。已经采完的不再重跑。任一端失败保留首错，另一端独立推进。

A2 使用原 06R native 的镜像、设备顺序和 Engram 放置。A3 保持 07C-b 的四卡双 DIE 主组、镜像和 MoE 策略。各自设置 SOC、ROUND、DEVICES、IMG、MODEL_DIR、DOCKER_BIN、RUNTIME，A2 再设置 NODES。只测 L128，正式计时在独立采集之前结束。记录正式 step 仅用于判定本次采集环境与原基线差异。不要把 profiler 的周期当成正式时延。

```bash
set -euo pipefail
umask 077
: "${SOC:?a2 或 a3}" "${ROUND:?新轮号}" "${DEVICES:?原八路}" "${IMG:?基线镜像}"
: "${MODEL_DIR:?1214 元数据目录}" "${DOCKER_BIN:?专用测试环境入口}" "${RUNTIME:?原 runtime}"
case "$SOC" in
  a2) task=06s; more=(--kernel-cores 20 --engram-nodes "${NODES:?原放置}") ;;
  a3) task=07d; more=(--kernel-cores 24 --a3-ep-allgather) ;;
  *) exit 2 ;;
esac
ID=$("$DOCKER_BIN" image inspect "$IMG" --format '{{.Id}}')
test -n "$ID"
OUT="$PWD/runs/$task-trace-r$ROUND"
test ! -e "$OUT"
PROFILE=fast-qb-wo-tail-ep
./bench8.sh run --soc "$SOC" --offline --version 0.35 --docker "$DOCKER_BIN" --runtime "$RUNTIME" \
  --devices "$DEVICES" --image "$ID" --model "$MODEL_DIR" --weights dummy --profiles "$PROFILE" \
  --draft graph --context 8192 --tokens 256 --lengths 128 --repeat 2 --temperature 1 --seed 77 \
  --memory 0.90 --hccl-mode deterministic --sum-method native --prepare-t6 compare --triton-cache \
  --rank-trace --prepare-trace --timeout 1800 "${more[@]}" --output "$OUT"
```

离线读取三个独立采集目录。使用 `prepare-trace/single` 作为主结果，确认捕获模式、覆盖和周期有效性。每端只提供脱敏汇总，勿发送原始 trace、路径、设备序号或输入。

```bash
python3 -B - "$OUT/$PROFILE" <<'PY'
import sys,json
from pathlib import Path
sys.path.insert(0,'deploy/ascend')
from rank_trace import validate
root=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text())
p=read(root/'prepare.json')
row=p['lengths']['128']
print('check',p['greedy_match'],p['checked_steps'],row['same_output'],row['same_counters'])
for mode in ('single','off','fused'):
    path=(root if mode=='off' else root/'prepare-trace'/mode)/'operators/128'
    trace=read(path/'summary.json')
    data=read(path/'ranks.json')
    assert trace['prepare_mode']==mode and trace['rank_trace']
    validate(data,8,trace['cycles'])
    print(mode,'formal ms',row[mode]['mean'],row[mode]['p95'],'profile ms',trace['device_cycle_ms'])
    for k,v in data['sections'].items():
        print(k,*(round(v[m],4) for m in ('mean_gap_ms','mean_reduce_ms','spread_ms','residual_ms','cycle_ms')))
    if mode=='single':
        print('calls',trace['records_per_cycle'],'shared',trace.get('shared_side_ms'),trace.get('shared_concurrent_ms'))
        print('stages',trace.get('stage_cycle_ms'))
        for op in trace['by_name'][:12]:
            print(op['op'],round(op['calls_per_step'],2),round(op['mean_us_per_step'],2))
PY
```

回报平台、轮次、提交、正式数值及上述摘要。重点是 single 的 target_att、target_ffn 各 40 处、draft 与 other 的分段，附首要耗时内核。spread 是局部间隔差异，residual 包含其他开销，两者都不能单独当作实际链路时间。若解析失败，先留存正式 `prepare.json` 及 capture 模式、原始 CSV 是否齐全和第一条异常，不重采。A2 命名 `dsv41-910-a2-R<轮号>-06s.txt`，A3 命名 `dsv41-910-a3-R<轮号>-07d.txt`。本轮后空闲待命。

---

## 已完成 · 06R 与 07C-b 八路基线补录

**仅离线复核。** 两个任务均已完成。主代理负责 A2，子代理负责 A3，禁止重跑、启动容器、触发设备作业、更改系统配置或重启服务。只用已有数据。若前次已明确回报某字段则无需重复，只补齐缺项。完成后待命。

* A2 用 06R-sum 的 native 目录，补齐两长度 single 的设备五段、主机到达偏差和种子一致性。
* A3 用 07C-b 的 base 目录，补齐 single 的吞吐与接受长度、设备五段和四种子逐项布尔结果。核对已有启动记录，确认本次报告中的容器级隔离设置有无证据。区分启动命令显式选项、本地包装器、守护进程默认与推测。只报告证据类别、是否有显式放宽、是否仍待管理员处理。若证据不足则填未知，不做任何运行时实验。
* 两端都使用同一工具重算。正式 single 吞吐用 single 自己的数据。独立事件诊断不能与正式计时相加减。88 次归约微测含主干和草稿，不能当成主干图实测通信耗时。

```bash
set -euo pipefail
python3 -B - "${ROOT8:?已有的 native 或 base 目录，内含 plan.json}" <<'PY'
import sys
from pathlib import Path
from statistics import mean
sys.path.insert(0,'deploy/ascend')
from b3_compare import summary,read
from b3_review import PHASES
root=Path(sys.argv[1])
p=read(root/'plan.json')
profile='fast-qb-wo-tail-ep'
assert (p['weights'],p['sum_method'],p['hccl_mode'],p['profiles'])==('dummy','native','deterministic',[profile])
info=summary(root/profile,8,profile)
for mode in ('off','single','fused'):
    for length in ('128','2048'):
        perf=info['lengths'][length][mode]
        print(mode,length,{k:perf[k] for k in ('mean','p95','accept','decode_tps','norm4661','same_output','same_counters') if k in perf})
        if mode!='single':continue
        diag=info['events'][mode][length]
        print('cycles',diag['samples'])
        for k in ('cycle_ms', *PHASES):
            times=[r[k] for r in diag['ranks']]
            print(k,'rank0/min/mean/max',*[round(t,4) for t in (times[0],min(times),mean(times),max(times))])
        print('skew',{k:v for k,v in diag.get('worker',{}).items() if k.endswith('skew_ms')})
    cpu=info['cpu'][mode]
    print(mode,'cpu greedy',cpu['greedy_match'],'lookup_us',cpu['phases'].get('lookup',{}).get('wall_mean_us'))
PY
```

分别回报 `dsv41-910-a2-R<轮号>-06r-base.txt` 和 `dsv41-910-a3-R<轮号>-07cb-base.txt`。首行注明平台和轮号。不要包含地址、路径、设备号、原始命令或配置。

---

## 已完成 · A3 07C-b 八路 dummy 验证（勿重跑）

本次仅放行已获准的专用测试环境中下面的一次实验。使用 07C 原有镜像、原四卡各双 DIE 布局和相同运行时。只使用隔离的专用测试资源。保持生产环境不动。不得修改系统、容器安全策略、守护进程、运行时参数、驱动或重启服务。不得重新构建、重新拉取镜像、启用特权容器或运行其他工作负载。先查占用、本机授权及测试配置是否允许，条件不满足则报阻断。测试结束后保持空闲，报告运行环境是否仍需管理员收尾。

**只改 MoE 路由策略**。原有共享专家融合依赖归约前的结果，当前流式专家要求 AllGather 分发。本轮新增 `--a3-ep-allgather`，通过只读挂载的 Python 代码，切换本进程的 MoE 通信策略，保留真实八路进程组、HCCL 确定性、原生求和、EP8、24 核及原先的所有数值与覆盖检查。这里的 AllGather 用于分发专家，与 A2 的隐藏状态求和替换无关。

```bash
set -euo pipefail
umask 077
: "${ROUND:?本机新轮号}" "${A3_DEVICES:?07C 原八路}" "${MODEL_DIR:?1214 元数据目录}"
: "${IMG_07C:?07C 已有组装镜像}" "${DOCKER_BIN:?原专用测试 Docker 入口}"
OUT="$PWD/runs/07cb-a3-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
ID=$("$DOCKER_BIN" image inspect "$IMG_07C" --format '{{.Id}}')
test -n "$ID"
PROFILE=fast-qb-wo-tail-ep
flags=(--soc a3 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
       --devices "$A3_DEVICES" --image "$ID" --profiles "$PROFILE" --kernel-cores 24
       --weights dummy --model "$MODEL_DIR" --hccl-mode deterministic --sum-method native
       --draft graph --tokens 256 --repeat 4 --lengths 128,2048 --seed 77 --temperature 1
       --memory 0.90 --context 8192 --prepare-t6 compare --prepare-cpu --prepare-events
       --diagnose --triton-cache --timeout 1800 --a3-ep-allgather)
./bench8.sh plan "${flags[@]}" >"$OUT/plan.json"
./bench8.sh run "${flags[@]}" --output "$OUT/base"
python3 -B - "$OUT/base/$PROFILE" "$OUT/paired.json" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,'deploy/ascend')
from b3_compare import summary, save
folder=Path(sys.argv[1])
save(Path(sys.argv[2]),summary(folder,8,folder.name))
PY
```

* 先确认 8 个 worker 的 `LX_A3_EP_POLICY` 与 `inspection.json` 中的 `moe_policy`；同时检查各 rank 主干 40 层、草稿 3 层实际覆盖、共享专家合并与并行覆盖。若失败立即停止，保留上述检查能取得的内容及最早异常；不准移除断言、伪造 world size、替换通信或自动回退重跑。
* 回报两长度 off/fused/single 的 mean、P95、实际吞吐、接受长度、每种子输出和计数一致性、8 路检查覆盖以及独立 target / draft / between 分段。若只完成引擎未通过报告，标明具体失败阶段。回报 `dsv41-910-a3-R<轮号>-07cb.txt`。

## 已完成 · A2 06R-sum 离线证据（勿重跑）

只读原结果，不用设备，不启动容器。先列出 Gather 组最早的 report 异常类别及具体校验字段。下列分析只读取现有的两套输出，不修改原件。若任一步缺文件或断言中止，先报已有信息和首个缺项，保留所有门限。

```bash
set -euo pipefail
: "${REF06R:?已有的 06R-sum 根目录}"
python3 -B - "$REF06R" <<'PY'
from pathlib import Path
import sys,json
sys.path.insert(0,'deploy/ascend')
from b3_compare import summary,read,MODES
from b3_review import review_stage
root=Path(sys.argv[1])
prof='fast-qb-wo-tail-ep'
stages={}
for method in ('native','gather'):
    folder=root/method/prof
    done=read(folder/'done.json')
    inspected=read(folder/'inspection.json')
    print(method,done['hccl_mode'],done['sum_method'],done['hccl_env'],
          [r.get('hidden_sum') for r in inspected])
    data=summary(folder,8,prof)
    print('review',review_stage(folder,data,None))
    for m in MODES:
        print(m,'lookup',data['cpu'][m]['phases'].get('lookup'))
    stages[method]=[json.loads(x) for x in (folder/'prepare.jsonl').read_text().splitlines()]
assert len(stages['native'])==len(stages['gather'])==28
for i,(a,b) in enumerate(zip(stages['native'],stages['gather'])):
    key=('mode','prompt','seed','tokens','temperature')
    assert all(a[k]==b[k] for k in key)
    print(a['mode'],a['prompt'],a['seed'],'same_hash',a['sha256']==b['sha256'],
          'same_counts',None if i<4 else a['counters']==b['counters'],
          'same_steps',None if i<4 else len(a['step_ms'])==len(b['step_ms']))
PY
```

分开给出组内 off 重放、两个候选相对本组 off、跨组同模式同种子的差异。补充两长度 P50/P95 各自定义、mean、接受长度、诊断分段及可用的 CPU 查表时间。若 CPU 阶段未采集查表，不用别的耗时代替。只报摘要 `dsv41-910-a2-R<轮号>-06r-review.txt`，不要上传原始数据。

---

## 已完成 · 06R 通信对照（勿重跑）

八路专家与归约联合测试中，Gather 在两次路由重放下都快于 FP32 AllReduce。核对 A2 自己的 02E 精度数据，区分纯 BF16 AIV、AIV + Gather 和 AIV + FP32。另一平台的纯 BF16 结果不能用于否定本机的 Gather。目标是检验联合测试的收益能否进入整步。06R 的采样验证融合不在本次对照中。

1. 复用 A2 的 02E 六条精度记录。确认 Gather 的两轮 `consistent_across_passes` 都为真，连续和交错两组相对参考的超差数都为零。可按下方 07B 离线方法复算，传入 A2 精度组原始文件。原件不全则只做一次同机 `comm-check --comm-precision`。只在 [AIV 适用条件](agent-bench8.md#无权重八路通信对照) 满足、独占一个对称八路域、无其他通信组、镜像未预置强制确定性及 AIV 时继续。精度不通过则停，禁止使用纯 BF16 AIV 替代。
2. 使用 06P 的 A2 组装镜像和元数据、06M 的八路顺序和 Engram 节点。只用同一个镜像 ID，复用原 Docker 及运行时。若缺少 `hidden-sum` 或其他能力标签，不重建，先报告。先跑确定性原生求和，再跑 AIV + 固定顺序 FP32 累加的 Gather。候选同时改变展开模式和求和方法，只能报告组合效果。每个进程内部各测 off、fused、single。

```bash
set -euo pipefail
umask 077
: "${ROUND:?新整数轮号}" "${IMG_H:?A2 原组装镜像}" "${MODEL_DIR:?1214 元数据}"
: "${DEVICES:?八路原顺序}" "${NODES:?原八路节点顺序}"
OUT="$PWD/runs/06r-sum-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
DOCKER_BIN=${DOCKER_BIN:-docker}
PROFILE=fast-qb-wo-tail-ep
ID=$("$DOCKER_BIN" image inspect "$IMG_H" --format '{{.Id}}')
test "$("$DOCKER_BIN" image inspect "$ID" --format '{{index .Config.Labels "io.dsv41.hidden-sum"}}')" = 1
common=(--soc a2 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
        --devices "$DEVICES" --engram-nodes "$NODES" --image "$ID" --profiles "$PROFILE"
        --kernel-cores 20 --weights dummy --model "$MODEL_DIR" --draft graph
        --tokens 256 --repeat 4 --lengths 128,2048 --seed 77 --temperature 1 --memory 0.90
        --context 8192 --prepare-t6 compare --prepare-cpu --prepare-events --diagnose --triton-cache --timeout 1800)
for sum in native gather; do
  mode=deterministic
  if [[ "$sum" == gather ]]; then mode=aiv; fi
  ./bench8.sh run "${common[@]}" --hccl-mode "$mode" --sum-method "$sum" --output "$OUT/$sum"
  python3 -B - "$OUT/$sum/$PROFILE" "$OUT/$sum-paired.json" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'deploy/ascend')
from b3_compare import summary, save
folder=Path(sys.argv[1])
save(Path(sys.argv[2]),summary(folder,8,folder.name))
PY
done
```

3. 先看各自的双长度贪心、8 rank 覆盖和回退、四种子 `same_output` 及 `same_counters`。再跨进程按 `prepare.jsonl` 的 mode、prompt、seed、tokens、temperature 对齐四条检查与 24 条计时，比较输出摘要和计时请求的计数及间隔数。方法间数值分歧须单列，即使各自可复现也不能当作等价提速。确认实际 HCCL 环境和 `inspection.json` 的 hidden_sum 覆盖。任一进程出错不自动重试，保留已完成数据与首错。
4. 主指标为 single 的两长度 mean、P95、接受长度、四个配对种子的步时差与独立诊断 target / draft。另给 off、fused 和各组最慢 rank 的主机查表时间。若两进程主机状态不同，报告混杂因素，不跨慢态推断通信收益。回报 `dsv41-910-a2-R<轮号>-06r-sum.txt`。本轮不扩展到真实权重。

## 历史记录 · 07C 八路 dummy 整模（暂停，禁止执行）

复用 07B 已通过的四卡各双 DIE 布局与顺序，单通信域独占。暂停另一拓扑，不加临时补丁。基线为确定性 HCCL、原生求和、EP8、24 核、BS1、DSpark K5。先获取同引擎 off、fused、single 的对照。只允许本轮一次离线组装独立 A3 镜像，已有本次同提交同配置的镜像时复用。勿覆盖旧标签。使用 1214 元数据和 0.35 openEuler A3 基础镜像。

```bash
set -euo pipefail
umask 077
: "${ROUND:?新整数轮号}" "${A3_DEVICES:?07B 主组}" "${MODEL_DIR:?1214 元数据目录}"
OUT="$PWD/runs/07c-a3-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
DOCKER_BIN=${DOCKER_BIN:-docker}
IMG="dsv41-8rank:a3-07c-$(git rev-parse --short HEAD)-r$ROUND"
PROFILE=fast-qb-wo-tail-ep
common=(--soc a3 --version 0.35 --offline --docker "$DOCKER_BIN" --runtime "${RUNTIME:-auto}"
        --devices "$A3_DEVICES" --image "$IMG" --profiles "$PROFILE" --kernel-cores 24 --weights dummy)
run=(--model "$MODEL_DIR" --hccl-mode deterministic --sum-method native --draft graph
     --tokens 256 --repeat 4 --lengths 128,2048 --seed 77 --temperature 1 --memory 0.90
     --context 8192 --prepare-t6 compare --prepare-cpu --prepare-events --diagnose --triton-cache --timeout 1800)
./bench8.sh plan "${common[@]}" "${run[@]}" > "$OUT/plan.json"
if ! "$DOCKER_BIN" image inspect "$IMG" >/dev/null 2>&1; then
  ./bench8.sh build "${common[@]}" --build-jobs 6
fi
./bench8.sh run "${common[@]}" "${run[@]}" --output "$OUT/base"
python3 -B - "$OUT/base/$PROFILE" "$OUT/paired.json" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'deploy/ascend')
from b3_compare import summary, save
folder=Path(sys.argv[1])
save(Path(sys.argv[2]), summary(folder,8,folder.name))
PY
```

汇报两长度三模式 mean、P95、接受长度、实际吞吐、贪心配对、每种子输出与计数一致性、8 rank 覆盖与回退、分阶段时延。保存 `paired.json`，校验失败不宣称有效加速。先报 `dsv41-910-a3-R<轮号>-07c.txt`。汇总脚本只复用通用八路校验函数，不使用 A2 启动器。

**补齐 07B 的跨进程检查**。从 07B 已有精度文件离线计算，无需占卡。原始文件没有 `consistent_across_passes`，导出器会根据两轮各 rank 的输出摘要计算。若只剩导出结果，直接读其中的该字段。

```bash
python3 -B - "${COMM_PREC:?07B 精度组原始 comm.json}" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'deploy/ascend')
from feedback import communication
rows=communication(Path(sys.argv[1]))
assert len(rows)==6
for row in rows:
    print(row['mode'],row['consistent_across_passes'],row['fp_ref_mismatches'],row['spaced_fp_ref_mismatches'])
PY
```

对照两轮 aiv-fp32 的一致性和两类偏差。88 次连续归约的加速不能直接换算为整步收益。此轮不启用 AIV 引擎，不启动第二个实例。

---

## 已完成 · 06R 预检、06Q 与 07B 的复现步骤（不再执行）

## A2 主代理 · 06R 预检

06Q 采样校验通过，整步没有提速。保留 06P。下一项融合验证需要先从已有诊断分清 T6→T5 和 T5→T6 的时间。并行做下面两项，一项只读历史文件，一项独占八路。无需重编、启动模型或重跑 06Q。

1. 从 06P、06Q 的 `one/summary.json` 提取两个长度下 single 与 off 的 target、between、draft、before，另给出四种子配对的 single 整步差（候选减基线）。缺项直接标明，独立诊断与正式计时不相减。把 between 和 draft 分开给出，不能把整段时间算成采样可节省时间。验证融合新代码另行发布。
2. **八路 W4A8 与通信联合测试**。复用已通过一致性检查的两种求和方法，免去重复的通信单测。仅当 [AIV 单通信域条件](agent-bench8.md#无权重八路通信对照) 满足，且镜像未强制确定性时执行。若已有同组同版的三份联合数据，直接复查。

```bash
set -euo pipefail
umask 077
: "${ROUND:?新整数轮号}" "${DEVICES:?已分配的 A2 八路}"
OUT="$PWD/runs/06r-chain-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
for mode in inherit aiv-gather aiv-fp32; do
  env -u MODEL_DIR ./bench8.sh quick-check --soc a2 --version 0.35 --offline \
    --docker "${DOCKER_BIN:-docker}" --runtime "${RUNTIME:-auto}" --devices "$DEVICES" \
    --comm-world 8 --ep-chain "$mode" --timeout 600 --output "$OUT/$mode"
done
```

从各组 `quick.json` 的 `cases` 报告 reduce_link、route、route_reduce、route_reduce2、even、even_reduce、even_reduce2 的最大 rank P50 和最大 rank P95（µs）。主要比较两次 route_reduce 是否均胜过 inherit，再看均匀路由下变化。联合测试仅用于判断通信在计算间隙是否仍有收益。回报 `dsv41-910-a2-R<轮号>-06r-pre.txt`，若无空闲八路先交只读结果。

## A2 · 06Q 单卡草稿采样

**P0** 使用 06P 同一块获准的 910B3。复用原来 0.35 openEuler 组装镜像、首个设备、原节点顺序与 1214 元数据。先在本机定位 06P 根目录 `REF06P`，其中应有 `one/inputs.json` 及 `one/summary.json`。保持原容器运行时选项。只需一次 dummy 引擎启动，首次 Triton 编译可能花费时间。

本轮只改 T5 采样。把五个位置的无状态随机数与首轮 16 个概率块并行生成，后续细采样读取已写入的舍入后 logits。五次条件概率计算依序执行。主干验证、拒绝采样、通信、输入准备和其余权重均按 06P 运行。仅允许 1 个物理 rank，逻辑 TP8+EP8，20 核，BS1，K5。脚本在准备阶段验证 6 组输入各 27 项结果，检查捕图中 5 次 prepare 和 5 次 sample。采样改动对 off、fused、single 三组同时生效，必须分别对照 06P 同名组。

```bash
set -euo pipefail
umask 077
: "${REF06P:?原 06P 根目录}" "${ROUND:?新轮号}" "${IMG_H:?原组装镜像}"
: "${MODEL_DIR:?原元数据目录}" "${DEVICES:?原顺序}" "${NODES:?原顺序}"
export IMG_H MODEL_DIR DEVICES NODES
OUT="$PWD/runs/06q-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
flags=(--output "$OUT" --profile fast-qb-wo-tail-ep --standalone --draft-sample --timeout 900)
# 若 06P 显式指定了 --runtime 或 --docker，在 flags 中原样补上。
python3 -B deploy/ascend/b3_compare.py plan "${flags[@]}" >"$OUT/plan.json"
python3 -B deploy/ascend/b3_sample_diff.py "$REF06P" --plan "$OUT/plan.json"
python3 -B deploy/ascend/b3_compare.py one "${flags[@]}"
python3 -B deploy/ascend/b3_sample_diff.py "$REF06P" --trial "$OUT" | tee "$OUT/paired.json"
```

1. 预检不通过就停，报告不一致字段。禁止修改 06P 证据、放宽断言或自动重跑基线。
2. 核对 `DRAFT_SAMPLE_CHECK`、`DRAFT_SAMPLE_CAPTURE` 与 `shard.json`。报告 4 条贪心检查和 24 条计时记录的跨轮配对，含时延间隔数、输出、一致性计数。若 `gate_ok=false`，保留差异的模式、长度、种子和字段，回退 06P。
3. 给出两个长度的 single 均值、P95、归一吞吐、接受长度、四个种子的差值以及两轮 target、between、draft 分段。另报 off 和 fused 是否同向变化。正式数据与独立诊断分开。跨进程结果只作观察。不得据此扩至多卡或推算八路收益。
4. 回报 `dsv41-910-a2-R<轮号>-06q.txt` 后等待下一阶段。若启动失败，注明预检、编译、捕图、数值检查或引擎运行中的首个失败点。

---

## A3（16-DIE）· 07B 八路 HCCL 展开模式 + Gather 精度 + 拓扑对照快测

两套布局可以共用部分 DIE，须依次独占测量。精度对照不要传 `--hccl-mode`，容器内不能强开 `HCCL_DETERMINISTIC=true`。若已强开，保留其他结果并报告冲突，不修改系统设置。07A 的 5.176 ms 是连续 88 次归约的微测结果。请同时报告与计算交错时的增量 `added_ms`，实际整步留到 07C 验证。

**P0** 在 16-DIE A3 环境上，拉取最新干净 `main`，复用已有 `v0.35.0rc1-a3-openeuler` 基础镜像，不加载权重，不重建镜像。先只读运行 `npu-smi info` 与 `npu-smi info -t topo`（仅本地判断卡内/跨卡拓扑与空闲情况，不把原始拓扑矩阵或物理卡号写入回传文本）：

1. **`07B-1`（展开模式对照，~45s）**：在 `07A` 同一组空闲 8 DIE（`A3_DEVICES`）上执行默认 `comm-check`（自动做 `inherit` vs `aiv`/`default` 四轮 ABBA，并打印各自实际 `HCCL_OP_EXPANSION_MODE`）。
2. **`07B-2`（Gather/FP32 精度与速度对照，~60s）**：在同一组 `A3_DEVICES` 上执行 `comm-check --comm-precision`（正反序各一轮，共六条记录，对比 `aiv`、`aiv-fp32`、`aiv-gather` 的 88 次归约耗时、`added_ms` 与跨进程确定性）。
3. **`07B-3`（可选拓扑对照，~45s）**：若本机 16 个 DIE 全部空闲，按本地 `npu-smi info -t topo` 构造与 `A3_DEVICES` 不同的另一组 8 DIE 布局 `A3_DEVICES_ALT`（即：若 `A3_DEVICES` 是 **4 卡×2 DIE**，则 `A3_DEVICES_ALT` 取 **8 卡×1 DIE**；反之亦然；若其余 DIE 有占用则跳过本项并说明），在 `A3_DEVICES_ALT` 上跑一次 `comm-check` 展开模式对照。

```bash
set -euo pipefail
umask 077
: "${A3_DEVICES:?与 07A 相同的 8 个空闲 A3 逻辑 DIE}" "${ROUND:?新整数轮号}"
DOCKER_BIN=${DOCKER_BIN:-docker}
OUT="$PWD/runs/07b-a3-r$ROUND"
test ! -e "$OUT"
mkdir -p "$OUT"
npu-smi info > "$OUT/smi-before.txt" 2>&1 || true

common=(--soc a3 --version 0.35 --offline --docker "$DOCKER_BIN" --comm-world 8 --timeout 420)
# 1) inherit vs aiv/default 展开模式对照
env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --devices "$A3_DEVICES" --output "$OUT/comm-exp"
python3 -B deploy/ascend/feedback.py --comm "$OUT/comm-exp/comm.json" --soc a3 --round "$ROUND" --dest "$OUT/comm-exp-report"
# 2) aiv vs aiv-fp32 vs aiv-gather 对照
env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --devices "$A3_DEVICES" --comm-precision --output "$OUT/comm-prec"
python3 -B deploy/ascend/feedback.py --comm "$OUT/comm-prec/comm.json" --soc a3 --round "$ROUND" --dest "$OUT/comm-prec-report"
# 3) 可选：若 16 DIE 均空闲且已设置另一拓扑 A3_DEVICES_ALT（4卡x2DIE <-> 8卡x1DIE）
if [[ -n ${A3_DEVICES_ALT:-} ]]; then
    env -u MODEL_DIR ./bench8.sh comm-check "${common[@]}" --devices "$A3_DEVICES_ALT" --output "$OUT/comm-alt"
    python3 -B deploy/ascend/feedback.py --comm "$OUT/comm-alt/comm.json" --soc a3 --round "$ROUND" --dest "$OUT/comm-alt-report"
fi
```

- **A3 汇报要点**（命名 `dsv41-910-a3-R<轮号>-07b.txt`，脱敏，不泄露主机名、物理卡号、路径或原始拓扑矩阵）：
  1. `07B-1`：`inherit` 与对照模式（标明是 `aiv` 还是 `default`，及两侧 `HCCL_OP_EXPANSION_MODE` 值）的两轮 `mean_ms / p50_ms / p95_ms / us_per_call / added_ms`，从原始 comm.json 的 env 读取实际生效的设置。按 added_ms 和 P95 一起判断。
  2. `07B-2`：`aiv`、`aiv-fp32`、`aiv-gather` 各自两轮 `mean_ms / p50_ms / p95_ms / us_per_call / added_ms`、`consistent_across_passes`、`fp_ref_mismatches`。单独报告重复性、跨 rank 一致性和相对 FP32 参考的偏差。
  3. `07B-3`：仅以抽象标签标明 `A3_DEVICES` 与 `A3_DEVICES_ALT` 分别属于 `4-card x 2-die` 还是 `8-card x 1-die`，给出两套拓扑在最快展开模式下的 `mean_ms / p50_ms / added_ms` 对比（若因其他 DIE 占用跳过则注明）。
  4. 顺带只读汇报本机是否已有组装好的 A3 引擎镜像，核对 `weights-v2`、`hidden-sum`、`hccl-mode`、`hccl-deterministic` 标签及可用 dummy 元数据状态，便于下一步直接启动 `07C` A3 八路 dummy 引擎基线。完成后待命，不重试。

---

## 历史已完成项（不重跑）

### A2 · 06P 单卡 `fast-qb-wo-tail-ep` 零重编对比快测（已完成，R72：健康会话全绿，`single 9.94 / 10.95 ms`、`fused 10.00 / 10.94 ms`，相对 `overlap-ep` 净省 ~0.10 ms）
### A3（16-DIE）· 07A 八路零权重基线快测（已完成，R71：host 全项健康 ≤1.204× 无慢卡退化，`HCCL_DETERMINISTIC=true` 零开销，默认 `reduce88 5.15 ms`）
### A2 · 06O 8 路径 DMA 绕行 + 频功核查（已完成，R70：定性主机/PCIe 通路退化，设备内 `local2m`/`vec_local2m` 均 35–39 µs）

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
