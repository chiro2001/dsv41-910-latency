# TP2 Wo_A 的 Ascend C 原型

针对 Ascend910_9382 的一个 TP2 分片。激活为 4、5 或 6 行连续 BF16，每行 4 组、每组 4096 个元素。权重为 4×4096×1024 个 BF16，每层读取 33,554,432 字节。输出每行 4096 个元素。无偏置，不拆 K 做跨核归约，不修改 Wo_B 或进程组。

## 布局和调度

每组 1024 列由 6 个核独立处理，前四个各 176 列，后两个各 160 列。每个核按 `[4096/16, 列宽, 16]` 读取连续权重，沿 K 维按顺序加载。输入按 `[行,组,K]` 的行步长 16384 直接搬入 L1，转换 NZ 后每核占 128 KiB。权重每轮先搬入 128、256 或 512 个 K，按固定数量的环形缓冲区预取。256×4 时最宽的核共占 480 KiB L1。两个 L0A/L0B 缓冲区交替读取 64 个 K，Mmad 使用单个 FP32 累加器，最后由 Fixpipe 直接舍入 BF16 并写回原始行步长。每个核每次只写自己的列。

代码在 `woa910.asc`。设备动态库使用目标机的 `bisheng` 编译。原型通过 `woa_queue.cpp` 将内核加入相邻 PyTorch 算子的任务队列，使用当前流。引擎仍负责通信、QKV、缓存以及输出缓冲区。每张卡应先设为进程当前设备。仅适用于该分片及静态权重。

`LX_WO_A=asc:256x4x0x0` 四个数依次为 K 分块、L1 权重缓冲区数量、禁用权重 L2 缓存的提示、使用普通转置权重。最后两个数默认均为 0。最后一位设成 1 则保留转置 ND，加载时按行跨步转换 NZ，此时无须按条带重排。默认插件路径没有更改。未开启 `asc:` 时不加载任何自定义共享库。

`LX_WO_COMPACT=decode` 在模型加载结束后保留按核重排的权重，预填充或不匹配的行数临时恢复原始 ND，执行原有 TBMM。紧凑模式下参数的物理内容是重排结果，不可继续用于导出、热更新或其他读取参数的外部算子。`LX_WO_COMPACT=0` 保留完整原始 ND 副本以避免预填充的额外恢复开销。

## 构建与检查

在已加载项目环境的服务器进入 `attention/`。构建和 CPU 调试不需要占用 NPU。所有产物在本目录的 `tmp/` 里。

```bash
bash build_asc_queue.sh
bash build_asc910.sh
CPUDEBUG=1 bash build_asc910.sh 256x4x0x0 128x8x0x0 256x4x0x1
PYTORCH_DEVICE_BACKEND_AUTOLOAD=0 python asc910.py --simulator
PYTORCH_DEVICE_BACKEND_AUTOLOAD=0 python asc910.py --simulator --spec asc:128x8 --rows 6
PYTORCH_DEVICE_BACKEND_AUTOLOAD=0 python asc910.py --simulator --spec asc:256x4x0x1 --rows 6
```

CANN CPU 调试器运行同一份 Ascend C 源码。输入使用 −2 至 2 的整数，完整 FP32 点积精确。默认配置在 4、5、6 行共 61,440 个 BF16 输出均与 CPU 参考一致，另外两种布局各 24,576 个也逐值相同。CPU 检查仅验证坐标、事件配对、存储转换和整数点积。随机小数的累加顺序和实际延时需用设备测量。

单 DIE 测量采用与部署相同的环境，提前指定已分配的可见设备和逻辑设备 0。本地分片不进行跨 DIE 通信。

```bash
source ../moe/vendor.sh
python bench_asc.py --rows 6 --weights 40
```

`bench_asc.py` 比较原生 BF16 位模式。每个候选均检查两批独立输入，并校验图重放前后的全部输出。单独的流测试让前一算子生成输入，后一算子立刻消费输出，再改变输入并重放 6 次。性能采用 40 份独立权重，每组重放 6 次，基线和候选交替顺序各测 10 组。计时只包含设备图，预处理、图捕获和对比均在计时外。
