# 在昇腾 A3 上复跑

仓库根目录下运行命令。设备代码只在 Ascend910_9382 上做过测试。聚合脚本只依赖 Python 和 NumPy。使用独立的源码副本运行 NPU 测试，编译脚本会在本项目中生成动态库。

## 1. 准备环境

实验使用 Python 3.12、CANN 9.3.0.P253、torch 2.13.0、torch_npu 2.13.0.post1+dev20261216、vLLM 0.35.0（4cc0dd4c）、vLLM-Ascend 0.35.0rc1（4ec4888）。这些版本用于标识测试环境。依赖 vLLM 的私有接口、已构建的 vLLM-Ascend 自定义算子、Ascend C 编译器以及对应版本的 hc_pre 头文件。其他版本可能需要适配。

先按所用容器的安装路径加载 CANN 环境并进入对应 Python 环境。若 vLLM-Ascend 源码目录不同，调整以下路径。NPU 编号按实际分配设置。

```bash
export VLLM_ASCEND_DIR=/vllm-workspace/vllm-ascend/vllm_ascend
source env/base.sh
source moe/vendor.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=0
bash runner/build_910.sh --kernels-only
```

## 2. TP8 单分片回放

此步骤不依赖模型文件。使用独立 64 GiB DIE，加载 40 组不同的主干专家参数时仅分配阶段就占约 40.37 GiB。以下流程直接生成单分片程序需要的内核。

```bash
cd probes/w4a8
python3 prepare.py
python3 tpbuild.py
bash tpbuild/a3_stream_build.sh
bash tpbuild/a3_build.sh --candidate
bash mix_build.sh
bash wobuild.sh
bash gate_build.sh
bash join_build.sh
set -o pipefail
python3 rank_probe.py | tee rank_local.log
```

`trace40` 是完整独立专家分片，`trace4` 使用前四组主干参数，`dynamic4` 使用局部门控产生的专家编号。每种配置进行 96 次交错计时。输出包含首尾输入下的逐层检查和逐样本时长。旧的 [quick.sh](../probes/w4a8/quick.sh) 可另行复跑四组权重下的单 DIE 与双 DIE 筛选。脚本按自身目录切换工作路径，默认仅用逻辑设备 0。可用两个空闲 DIE 时，设置 `PAIR_DIES=0,1` 启用额外的两 rank 测试。

可选的预排布微测使用单独编译目录。预排布在计时之外执行。已发布的版本保留完整同步，性能低于默认 NZ 内核。

```bash
python3 p0build.py
bash p0build/a3_stream_build.sh
python3 p0.py
python3 p0screen.py | tee p0_local.log
```

### 43 层权重排布、融合与并行布局

按第 1 节编译公共内核后，在仓库根目录执行。脚本自行编译探针，输出到独立临时子目录，不会覆盖归档结果。一次只执行一个测试脚本。默认读取逻辑设备 0，可用 `DIE` 设置可见设备。

```bash
bash probes/w4a8/p01_repro.sh confirm   # 两轮 TP8 融合对照及相对时间线
bash probes/w4a8/p01_repro.sh full      # 包含 confirm 及预排布、分块、收尾消融
bash probes/w4a8/p01_repro.sh ep        # EP4、EP8 各两轮
bash probes/w4a8/p01_repro.sh slots     # 主干固定槽位与 96 组逐层输出对照
```

`full` 和 `slots` 需要约 72.1 GiB 额外的主机内存。测试机有 128 GiB 的主机内存配额。单 DIE 可用显存为 64 GiB。范围和数值检查见[融合记录](tp8-fusion.md)。

### 576 列 INT4 与 PTODSL 混合对照

先完成第 1 节。在仓库根目录运行。前两条命令仅用 Ascend C。后三条使用 [PTOAS 0.86 的隔离安装目录](pypto-910.md)，将 `PTO_OVERLAY` 指向含 `bin/ptoas`、`ptodsl/` 和 `ptoas/` 的目录。使用启用断言的 Python 和确认空闲的 A3 DIE。

```bash
bash probes/w4a8/p01_repro.sh narrow
bash probes/w4a8/p01_repro.sh convert  # 先核对原始 NZ 输出，再测转换后布局并采集相对时间线
bash probes/w4a8/p01_repro.sh hybrid "$PTO_OVERLAY"
bash probes/w4a8/p01_repro.sh down "$PTO_OVERLAY"
bash probes/w4a8/p01_repro.sh balanced "$PTO_OVERLAY"  # 192 列下，三种 QKV 各捕获四份图
```

混合构建从本地生成的 EmitC 文件中提取计算体，依赖 PTOAS 的输出格式及 CANN 头文件。只在上述版本上验证过。使用固定 T6/T5、短上下文和 TP8 尺寸，不能用含远程槽位的 EP 输入。结果归档见[投影](tp8-projection.md)和[混合编译](pto-mix.md)。

### TP8 按 token 分核与低时延回放

在第 1 节准备好公共库。以下实验可以单独复跑，每条命令均从编译对应探针开始。使用 CANN 的 PTO-ISA 头文件与仓库中的 S4 扩展，无需加载 PTOAS。Q_B 一组还会使用 vLLM-Ascend 0.35.0rc1 的预处理入口做单层检查。

```bash
bash probes/w4a8/p01_repro.sh qb   # 查询投影、部分旋转与异步下发
bash probes/w4a8/p01_repro.sh gs   # 拆分 INT4 激活，改变分配的向量核数
bash probes/w4a8/p01_repro.sh res  # 上投影让 6 个专家复用同一个输入
bash probes/w4a8/p01_repro.sh td   # 下投影分核、重排、局部同步合并
bash probes/w4a8/p01_repro.sh cp   # 压缩 KV 写回与副流对照
bash probes/w4a8/p01_repro.sh sa   # 短注意力与按 Top-K 顺序归并
bash probes/w4a8/p01_repro.sh sr   # 逆旋转融合与严格 FP32 投影
bash probes/w4a8/p01_repro.sh rx   # Wo_B 和 Q_A/KV 预取与局部同步
bash probes/w4a8/p01_repro.sh sh   # 双量化门控和共享专家的两次投影
bash probes/w4a8/p01_repro.sh sx   # 上下投影分开对照，另测仅替换草稿层
bash probes/w4a8/p01_repro.sh win  # 无压缩 KV 的主干滑窗和草稿共同可见窗口
bash probes/w4a8/p01_repro.sh nz # 576 列 W1 与 K=320 下投影的 43 层对照
bash probes/w4a8/ep8worker.sh # 在 AllGather 本地入口筛选并核对 EP8 主干和草稿
bash probes/w4a8/p01_repro.sh stream-ep # 逐层最忙分组，43 层交错对照
bash probes/w4a8/p01_repro.sh draft # 对照 T5 NZ、短前缀与共享专家合并
bash probes/w4a8/nz_worker.sh # TP8 直接读取 NZ，分别测 40 层主干和 3 层草稿的队列调用
bash probes/w4a8/pad_worker.sh # ModelSlim W2 预检、补零和队列回放
bash probes/w4a8/p01_repro.sh long # 256 条路由和两组新权重，保持短前缀
```

`qb`、`gs`、`res` 的主机权重暂存占用约 44.54 GiB，`td`、`cp`、`sa`、`sr` 和 `rx` 的 W2 双布局额外占 23.44 GiB。请另留框架、图、输出快照和临时张量的内存。每个布局切换和预热都在计时区间外完成。默认每个候选单独捕获两份图，报告包含种子、所有单次回放与独立采集的核时间线。每次执行会打印独立的 `repro.*` 结果目录。

## 3. TP2 裁剪引擎对照

在仓库根目录按 [x0ken0 的 1214 量化版本](https://www.modelscope.cn/models/x0ken0/DeepSeek-V4.1-Flash-1214-w4a8-Ascend) 的原始条款取得配置与分词器。仅将 [清单](../env/1214.sha256) 内的六个文件放入 `conf/1214/`。参考版本标识为 `ddde0ef06c9ecca0bbf94557c0a5fc83894121fe`。不需要下载权重。确认可用逻辑设备 0 和 1。使用新的输出名，防止已有结果被覆盖。

```bash
source env/base.sh
source moe/vendor.sh
bash runner/build_910.sh
python3 bench/run_record.py matched1 rerun_fast --print-only
python3 bench/run_record.py matched0 rerun_base
python3 bench/run_record.py matched1 rerun_fast
python3 bench/report.py results/rerun_base.jsonl results/rerun_fast.jsonl
python3 bench/verify_suite.py rerun_base/rerun_fast
python3 bench/windows.py results/rerun_fast.jsonl
```

`run_record.py` 从本地实验记录中读取设备和插件配置，只应用于可信记录。构建脚本先核对六个文件的 SHA-256，再生成裁剪模型目录。引擎用合成输入 ID 和 dummy 参数。请勿把结果解释为真实模型质量或真实接受率。

## 4. 数据范围

[引擎记录](../results/)保留基线、优化组合和部分消融，时间戳均转换成文件内相对时间。设备 CSV 保留名称、相对起点和时长。路由记录只含合成专家编号和派发计划。原始系统日志、机器连接配置、模型参数、编译二进制均不在仓库中。复核方法见 [bench/verify_public.sh](../bench/verify_public.sh)。
