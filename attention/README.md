# 1214 单请求短上下文注意力

本目录包含可独立调用的注意力子层，以及直接接入 vLLM 的输出投影实验。独立路径按 1214 形状和量化方式生成随机张量。引擎实验采用 e16 dummy 模型。两者均不能用于生成质量评估。主干每轮验证 6 行，DSpark 每轮草拟 5 行，输入为各层归一化后的 BF16 激活。

**双卡引擎先保留 Wo_B 原生布局**。建议以 `LX_WO_A=split:6x256x1 LX_WO_B=native LX_WO_COMPACT=decode` 作为比较基线。单 DIE 的局部测试曾显示 Wo_B 转 NZ 有收益，但双卡完整引擎的 `tpbank3` 记录中 Wo_B 约 43.6 μs，比 ND 慢约 8 μs。单卡保留原始输出投影。

针对 TP2 分片的 Ascend C 权重重排、编译方式和 CPU 验证见 [Wo_A Ascend C 原型](ASC.md)。

关于 513 至 8192 上下文的候选覆盖、跨层索引顺序、精确计算和投影压缩并行实验，见 [A3 中长上下文索引实验](INDEX.md)。

## 独立注意力链接入

从工程根目录导入。调用方负责指定和初始化当前 NPU，管理通信组，并在捕获前完成预热。使用原生 SMLA、QLI 前，先在启动 Python 的环境中执行 `source moe/vendor.sh`。使用 NZ 格式时，须在加载权重前设置 `torch.npu.config.allow_internal_format = True`。

```python
from attention import Attention910, AttentionPlan, DraftContext

plan = AttentionPlan(device, max_len=512, tp=tp, rank=rank)
target = [Attention910(plan, i) for i in range(40)]
draft = [Attention910(plan, i) for i in range(40, 43)]
write_draft_context = DraftContext(draft)

# 以下放入图内，positions 是连续的设备整数张量，首位置可以随重放改变。
step = plan.prepare(positions)
for i, layer in enumerate(target):
    partial = layer(normalized_hidden_for_layer(i), step)
    # tp > 1 时，此处对 partial 做 SUM 归约，再进入本层后续计算。

# context_x 来自目标层 37、38、39 的主投影和归一化。
# 无效上下文行将 context_positions 对应元素置负值。
write_draft_context(context_x, context_positions)
draft_step = plan.prepare(draft_positions, draft=True)
for i, layer in enumerate(draft):
    partial = layer(normalized_draft_hidden_for_layer(i), draft_step)
    # 草稿同样需要对局部输出做 SUM 归约。
```

- `positions` 和 `draft_positions` 分别有 6 和 5 个连续、递增、从零计数的位置。每个位置都须小于 `max_len`，包括本轮最远的草稿或验证位置。入口不回读设备张量，调用方在调度时按上界选择图。仅 `context_positions` 接受负数。
- 每个请求、每个 TP 秩各建一个计划。主干必须按层顺序执行，共享 C1/C2 长 KV。构造时各秩用同一 seed 和各自的 rank，Q-A、WKV、压缩和索引参数复制，Q-B 和输出各负责一部分头和组。TP2 每秩 32 个头、4 个组，单层返回 `[T,5120]` 的局部结果。
- `layer.prefill_kv(x)` 可从该层已有的 `[P,5120]` BF16 前缀激活填历史 KV，从位置 0 开始。草稿缓存使用 `main_norm(main_proj(aux_states))`。此函数仅初始化缓存，不计算前缀隐藏态。未初始化的历史行默认为零。
- 主干输入、草稿输入和共享上下文在图重放时通过原地址更新。每轮各调用一次 `plan.prepare`。共享上下文一次写入 1 到 6 行。每行的槽位使用逻辑位置，丢弃的行写入专用暂存区。

## 层语义

| 层号 | 压缩源 | 当前查询可以读取的行 |
| --- | --- | --- |
| 0、1 | 无 | 当前位置及之前的至多 128 行 |
| 2–7、8–13、14–19 | 分别为 2、8、14 | 128 行因果窗口，加上已完成的全部 C2 行 |
| 20–39 | 20 | 128 行因果窗口，加上已完成的全部 C1 行 |
| 40–42 | 无 | 草稿块前的至多 128 行和全部 5 行草稿 |

Wq_a 与 Wkv 共享一次逐 token 动态量化，合并为一次 INT8 GEMM。Q-A 经 RMSNorm 后再做 W8A8 Q-B，Q-B 后无额外 RMSNorm。每头 512 维，尾部 64 维做交错 RoPE。仅主干 2–39 层使用基数 160000 和 YaRN，其他层使用基数 10000。所有层带 FP32 sink 和 1/√512 比例，输出先做逆 RoPE 再经过分组 BF16 Wo-A 和 BF16 Wo-B。

C2 默认使用 FP32 投影和 32 行环形缓存，按连续两行逐通道对门控分数做 softmax，池化结果先转 BF16，再归一化和旋转。完整组 (2j, 2j+1) 仅在 2j+1 到达后发布，旋转位置是 2j。长度为 S 的序列可见 ⌊S/2⌋ 组，余数 S mod 2 用于恢复逐行因果边界。6 行验证无论起点奇偶都完成 3 组。奇数起点取上一轮的偶数行，并保留当前末尾尚未配对的偶数行。回退后被拒绝的槽在下次验证时覆盖。

## 何时可以跳过索引排序

对每个主干查询位置 p，压缩倍率为 r 时，可见压缩行的编号为 0 到 ⌊(p+1)/r⌋−1。总长度含本轮输入不超过 512 时，C1 最多有 512 行，C2 最多有 256 行。候选块大小为 8，最多只需 64 个块，低于 2048 的候选预算。只要这些有效行在连续缓存中均存在且索引分数有限，Top‑512 必然覆盖它们。引擎对结果过滤并按位置升序排序，因而可以直接构造同一张表。SMLA 使用 512 列，左侧依次放入可见行编号，其余填 −1。窗口和压缩行是两路不同的 KV，即使对应相同原始位置也要分别保留。

| 计划选项 | 本轮实际执行 | 后续长上下文 |
| --- | --- | --- |
| 默认 | 构造全选表，省去索引投影、索引缓存和 QLI | 若需切长图，须重新构建历史索引键 |
| `keep_index=True` | 全选，同时由 2、8、14、20 层写入 INT8 索引键和 FP16 缩放 | 保留了必要历史键，仍需将缓存、环形状态和逻辑页接入长图 |
| `full_indexer=True` | 执行索引键、8 个源层索引查询、原生 QLI、候选生成和复用、排序 | 仅作短图对照，当前代码不调度长图 |

切长图时不能只迁移压缩 KV。索引键由旋转前的潜变量投影得到，直接从 BF16 旋转后 KV 逆旋转会引入额外舍入。默认短图不会产生可供长图使用的索引键。本文的全选条件不涵盖缺页、截断历史、多请求或非连续位置。

## 验证与计时

进入本目录。CPU 参考测试可在装有 PyTorch 的环境中运行。使用 NPU 的命令只在已获分配的设备上运行，设备号指当前进程中的逻辑编号。

```bash
PYTORCH_DEVICE_BACKEND_AUTOLOAD=0 python verify_attention.py --tp 2
python bench_attention.py --device npu:0 --tp 2 --cases verify,graph,compare
python bench_attention.py --device npu:0 --tp 2 --full-indexer --cases qli
python bench_attention.py --device npu:0 --tp 2 --cases profile,full
```

- `verify_attention.py` 以逐行 FP32 计算、复数旋转和独立的按组投影为参考，检查窗口、奇偶残余、回退、草稿和 TP 布局。
- `compare` 用相同虚拟权重调用安装版 vLLM Ascend 的 V4.1 预处理、C2 池化、SMLA、分组输出投影。仅比较这些组件，未启动服务或完整引擎。
- `graph` 在捕获后更改输入和起始位置，对比相同缓存状态的 eager 输出。`qli` 检查 2、20、24 层的全选表与原生索引结果，包含填充值。
- `profile` 是单层微基准，可能命中缓存。`full` 逐层遍历 40 份独立目标权重，另计共享上下文 WKV 和三层草稿。使用非空随机缓存和固定归一化输入，统计设备事件耗时。未包含 TP 归约、主投影、mHC、MoE、Engram、词表和采样，也不代表端到端吞吐。
- `backend="dense", custom=False` 仅依赖 torch_npu，使用 144 行环形窗口和显式稠密掩码。`backend="smla"` 使用安装的 Ascend 自定义算子。`fast=True` 启用本目录的 Triton 融合实现。`strict_c2=False` 会将 C2 权重改成 BF16 并用 FP32 输出，属于精度变体。

## vLLM 输出投影插件

从工程根目录运行，使用分配给当前进程的设备。`attention.adapter.install()` 只修改各层局部输出投影，不修改 QKV、SMLA、索引、采样或 TP 归约。默认不影响其他行数的路径。仅面向权重不会热更新的 1214 模型。

```bash
DIES=0 LX_PATCH=kv910,qkv910,attention.adapter LX_WO_CHECK=1 \
  LX_WO_A=split:6x256x1 LX_WO_B=nz LX_WO_COMPACT=decode LX_WO_ROWS=4,5,6 \
  bash runner/run.sh --compile '{"mode":0}' --warmup 64 --out 384 \
  --repeat 1 --trace attention/wo_trial.jsonl
```

| 环境变量 | 含义 |
| --- | --- |
| `LX_WO_A` | 默认 `cube` 采用按组转置后的 BF16 权重和 64×512 Triton 分块。可选 `native` 走原算子，`nz` 先分配三维 ND，再转 NZ 且调用原生 TBMM |
| `LX_WO_B` | 默认 `nz` 采用原方向 BF16 权重，先转 NZ 再取转置视图。可选 `native`，`cube` 只用于舍入误差实验 |
| `LX_WO_ROWS` | 默认 `5,6`，可加入 4 行 |
| `LX_WO_COMPACT=1` | 对选为 `nz` 的矩阵，在模型加载后以同一逻辑形状替换参数的底层存储。原始投影算子继续负责所有行数，含 prefill。其他布局仍按指定行数旁路执行 |
| `LX_WO_COMPACT=decode` | Wo_A 采用可逆的转置视图（`split`、`nk`、`cube`）或 NZ，Wo_B 采用 NZ 时仅保留变换后的权重。其他行数恢复临时 ND 矩阵，沿用原预填充的累加顺序 |
| `LX_WO_CHECK=1` | 在图捕获前对常见的 5、6 行各比较一次。紧凑存储的检查使用换布局前的同形状测试输入 |

TP2 下每秩的 Wo_A 是 `[4,4096,1024]`，Wo_B 是 `[5120,4096]`。Wo_A 的 NZ 存储应有五个物理维度。先对二维基张量做 NZ 转换再 reshape，可能在 A3 上导致 `aclnnTransposeBatchMatMulWeightNz` 收到四维存储。局部插件的 `nz` 路径先新建三维 ND 并复制权重，再执行 `npu_format_cast(..., 29)`。避免与全局 `weight_nz_mode=2` 混用。

`LX_WO_COMPACT=1` 与 `LX_WO_A=nz` 同用时，128 行预填充会切换 Wo_A 的计算顺序，已观察到生成差异。若已有可用的显存余量，`LX_WO_A=split:6x256x1 LX_WO_B=nz LX_WO_COMPACT=1` 只替换 Wo_B 底层存储，让 Wo_A 在预填充继续使用原始 ND 副本。两种紧凑模式均保留引擎发起 TP 归约的逻辑，未替换通信算子。

### 复现单算子对照

```bash
cd attention
PYTORCH_DEVICE_BACKEND_AUTOLOAD=0 python bench_projection.py --cpu --tp 2
python bench_projection.py --tp 2 --rows 6,5,4 \
  --a native,nz,split:6x256x1,blocked:64x512x1 --b native,nz,nz_mm
bash bench_pair.sh
```

单算子基线为原生 `npu_transpose_batchmatmul` 和 `torch.nn.functional.linear`。每项默认使用 8 份不同权重、两套随机 BF16 输入。先比较全部输出，再在设备图中交替重放基线和候选，取八组设备事件计时的中位数。任何不相等元素都使该候选退出默认计时。布局名如 `nk:64x512x2`，依次表示转置存储、N 块宽度、K 块宽度和展开倍数。省略展开倍数会将输入通过 mask 补到 16 行。带展开倍数时使用精确行数。`blocked` 将每个 Cube 块所需权重连续存放，`fractal` 在块内按 16×16 小块排列，`nz:64x512` 直接读取按 FRACTAL_NZ 顺序准备的 BF16 张量。`split:6x256x1` 将每组的输出列切成 6 份，按 16 列对齐并让各份宽度最多相差 16 列。带冒号的选项只应用于单算子实测已通过的形状。`fractal` 和 `nz:...` 已检查 CPU 数据排布，未实测 NPU 内核。K 循环展开倍数取 2 或 4 时观察到舍入差异，保留为对照。

### 单 DIE 的双投影成对测量

`bash attention/bench_pair.sh` 可从项目根目录运行。调用前激活部署环境并使已分配的 DIE 在进程中映射到逻辑设备 0。脚本在一个进程、一个 DIE 上测试 TP2 每秩的局部输出矩阵，不发起跨秩通信。日志中 `native_us` 与 `test_us` 是 40 组不同权重串接 Wo_A→Wo_B 的每层均耗，再对 8 轮取中位数。每一轮交替先后次序，分别重放 6 次。表中差值取每轮配对差异的中位数。

| 输入行数 | 原生（μs） | `split:6x256x1+nz`（μs） | 配对节省（μs） | BF16 不同元素数 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 69.453 | 58.874 | 10.581 | 0 / 1,228,800 |
| 5 | 68.126 | 58.681 | 9.460 | 0 / 1,024,000 |
| 4 | 68.003 | 58.767 | 9.298 | 0 / 819,200 |

Wo_A 采用每组 6 份、4 组共 24 份的划分，匹配该 DIE 实测的 24 个 AIC。每组输出 1024 列分为 4 份 176 列和 2 份 160 列，沿 K 维每次读取 256 个元素。40 层 6 行投影的配对差约 0.423 毫秒。模型中的通信、并行流和其他权重读取会影响最终收益。

`projection_measurements.json` 保存 5 组实测参数和各候选结果。`tile_a1` 和 `tile_a2` 对照单算子，`tile_ab1` 对照双投影，`tile_prefill` 和 `tile_prefill2` 分别检查 TP1 和 TP2 的预填充。TP2 预填充 128、256、512 行时，Wo_A 的 NZ 路径分别出现 775、1,548、3,073 个不同的 BF16 元素，Wo_B 的 NZ 路径在这些测试中均零差异。

## 已测数据

环境为 Ascend910_9382、CANN 9.3.0.P253、torch_npu 2.13 开发版。原始数值和参数见 `measurements.json`，使用 `summarize.py` 可从测试日志提取，不包含输入或生成 token 序列。

### 独立注意力链

所有 TP2 行都只模拟一个秩，未包含通信。每轮从位置 250 开始，主干 6 行，草稿 5 行。随机权重和非空历史缓存，验证图与草稿图分别用 9 组设备事件计时，每组重放 4 次。耗时单位为毫秒。

| 日志名 | 每秩形状与配置 | 40 层验证 | 3 层草稿含上下文投影 |
| --- | --- | ---: | ---: |
| `layout_b0` | TP2，原始布局，短上下文全选 | 8.588 | 0.869 |
| `qli_b1` | TP2，NZ，完整 QLI | 9.520 | 0.858 |
| `tuned_1` | TP2，NZ，短上下文全选 | 8.344 | 0.863 |
| `tuned_2` | TP2，融合归一化与缓存更新、原生量化、Cube 双投影 | 6.854 | 0.687 |
| `tp1_b0` | TP1，同上 | 10.416 | 0.923 |

`qli_b1` 与 `tuned_1` 仅切换完整索引路径。两种方式在 9 个起点、3 个索引源层的有效列和 −1 填充值逐元素一致。独立 `tuned_2` 的 30 个 vLLM 组件对照中，Q 和 SWA 均逐元素一致，最终输出相对 L2 的最大值为 0.0002524。六次改变起点和输入后图重放与 eager 逐元素一致。双 Cube 输出投影存在浮点累加差异，不适合要求逐 token 一致的引擎场景。

```bash
python bench_attention.py --tp 2 --nz auto --wo-a cube --wo-b cube \
  --fast --separate-quant --cache-metadata --cases verify,graph,full,profile,compare
```

### 原生 vLLM 单卡

同一 DIE 依次独立重启引擎，`kv910,qkv910` 始终启用。每次使用相同的 seed 77、128 行输入、64 行预热、384 行输出，统计 77 个完整验证步。下表是该轮单次对照，不足以推断小于 1 毫秒的稳定差异。

| 配置 | 步长中位数（毫秒） | 峰值（GiB） | 与基线不同的 token 数 |
| --- | ---: | ---: | ---: |
| 仅基线 | 39.086 | 26.89 | 0 |
| Wo_A Cube、Wo_B Cube | 39.328 | 29.58 | 334 |
| Wo_A Cube、Wo_B NZ | 39.499 | 32.94 | 0 |
| Wo_A、Wo_B 整层 NZ，含预填充 | 39.586 | 26.89 | 357 |
| Wo_A 分 6 份、Wo_B NZ，`COMPACT=1` | 39.383 | 29.58 | 0 |
| 同上，`COMPACT=decode` | 39.406 | 26.89 | 0 |

表格顺序对应 `measurements.json` 中的 `proj_base`、`proj1`、`proj_nz`、`proj_compact`、`proj_split` 和 `proj_reverse`。双 Cube 版本在第 29 个输出 token 首次偏离，整层 NZ 在第 5 个 token 首次偏离。采用分 6 份 Wo_A 的两种方案均通过本轮逐 token 对照，单卡未观察到提速。保留原路径作为单卡基线。
