# T6 Gate 内联 Top6 校验

这个目录用于验证把 Top6 放入 Gate 末尾所需的数值和同步语义。单独启动的探针不用于测速。可在已激活 CANN、PyTorch 和 torch_npu 的 0.35 镜像中执行。需要 bisheng、g++、Python 开发头文件和一颗获准使用的空闲 DIE。

```bash
cd probes/engine8/route_inline
bash build.sh
python3 -B check.py --device 0 --grids 20 24
```

在 20C/40V 上仅指定 `--grids 20`。设备序号取进程可见序号。当前已在 910C 上复测 20 和 24 两个网格，910B3 独立验证待补。

`route.h` 接收连续、32 字节对齐的 FP32 logits [6,384] 和 FP32 bias [384]，写出互不重叠的 INT32 ids [6,6] 和 FP32 scores [6,6]。选择专家时加入 bias，归一化时使用加 bias 前的分数，最后乘以 1.5。仅适用本模型主干的六行无分组路由，调用方应保证输入范围和原生算子参数匹配。暂不支持草稿 Top3、其他激活函数或不同缩放。

## 在大核中接入

在 1 个 Cube 配 2 个 Vector 的混合核中，12 个 Cube 各写完 32 列 logits 后，所有参与核执行相同的调用。策略 1 使用混合全核同步。策略 2 由所有 Cube 在 FIX 上汇合，再由 C9–11 通知各自配对的 V18–23。每个 Vector 处理一整行。原型在这个阶段独占事件 10 和 6，要求上一次同号事件已消费、六个 Vector 可复用 UB 和 TPipe、所有线程采用同一策略。若同一 kernel 内还有后续读者，需另加就绪和可见性同步。当前两层试验由下一个 kernel 读取，未尝试在这里融合 W1。

```cpp
#include "route.h"
// After the gate has issued all twelve FIX writes, inside the mixed kernel.
dsv41_top6::pick(logits, bias, ids, scores, 2);
```

`check.py` 比较原生 `npu_moe_gating_top_k` 的 ID、浮点权重全部字节，检查输出两侧哨兵。包含全相等、跨排序块边界的并列、一个浮点步长的差值和随机输入。每次重放更新原地址的数据。单独探针以已完成的 logits 为输入，真实 FIX 生产者的验证见[两层结果](../../../docs/two-layer-flow.md)。测试不覆盖任意非有限输入或超出 FP32 指数范围的 logits。
