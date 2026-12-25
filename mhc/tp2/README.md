# TP2 注意力归约与 mHC 实验

适用于项目使用的 Ascend A3、vLLM-Ascend 0.35.0rc1、CANN 9.3.0.P253、torch_npu 2.13 开发版。模型是 E16 的 DeepSeek-V4.1-Flash-1214 W4A8 dummy，Wo_B 保留 BF16。这里只处理启动后已有的两个 vLLM 工作进程，输入为 5 或 6 个 token。

## 路径

安装版 `AscendDSAImpl._forward_o_proj` 依次执行 Wo_A、Wo_B。每个 TP2 进程可见的 Wo_B 权重为 [5120,4096]，Wo_A 输出为 [T,4096]。Wo_B 局部 BF16 结果经 RowParallelLinear、GroupCoordinator、NPUCommunicator 后先 clone 再调用 HCCL all_reduce，最后拷回注意力指定的输出。MoE 已使用原位归约，未改动。

- `mhc.tp2.adapter` 仅在 `attention.adapter` 绑定的 Wo_B 上工作，保留其 `_wo_a_bmm`。默认 `LX_TP2_AR=copy` 先由原 quant_method.apply 计算并写入注意力提供的可写输出，在这个输出上原位归约。 `LX_TP2_AR=out` 在无量化覆盖时可把 Wo_B 的 mm 直接写入同一输出，其他情况走 copy。未命中条件时保留原方法。
- `mhc.tp2.micro` 为可选微测，需最后加载。该插件在模型加载完毕后使用第一层 Wo_B 权重和本地构造的固定输入，计时后继续常规模型运行。微测含 AllGather 原型，日常模式无需加载。
- AllGather 原型拼接各进程 [T,5120] 局部 BF16 成 [2T,5120]，mHC 向量核在 post 前执行 FP32 加法，按 BF16 RNE 舍入后再转回 FP32 供 post。后面保持 `mhc.exact.fast` 模式 204 的计算顺序。模式 236 额外返回 BF16 加和，便于单独比对。AllGather 原型目前只在微测路径启用。

两种通信复用当前 vLLM TP 的 ProcessGroupHCCL，校验组成员、世界大小、后端与超时，不建立新进程组，不发送设备地址，不使用外部共享内存或自旋轮询。组的退出与失败处理由 vLLM 原有 worker 生命周期管理。原位路径不更改全局 all_reduce 接口的输出约定，不处理 EP、SP、DBO、OTP 以及带模块钩子或带偏置的投影。

## 运行

在项目根目录预先编译 `mhc` 和 `mhc/exact/fast` 后，使用相同环境运行以下步骤。CPU 检查仅使用 CANN 的 tikicpulib。

```bash
bash mhc/tp2/build.sh
bash mhc/tp2/cpu/run.sh
```

CPU 逐位对照记录在 `cpu_checks.txt`。T6 和 T5 共 56320 个 BF16 和、225280 个 post 输出，均与参考结果一致，包含舍入中点与抵消。该检查只覆盖新增的向量计算，HCCL 与图回放需双卡验证。

仅在两个逻辑设备均可用时，在既有 runner 参数上加入以下设置，保留其余已选插件与 `--tp 2` 参数。顺序要求是先安装 attention，再安装此处的 adapter，micro 最后安装。正常跑模型时省略 micro。

```bash
export LX_PATCH=attention.adapter,mhc.exact.fast.adapter,mhc.tp2.adapter,mhc.tp2.micro
export LX_WO_A=split:6x256x1 LX_WO_B=nz LX_WO_COMPACT=1 LX_TP2_AR=copy
DIES=0,1 bash runner/run.sh --tp 2 --compile '{"mode":0}' --out 384 --warmup 80 --repeat 2 \
    --trace results/tpar2.jsonl >results/tpar2.log 2>&1
python3 -B mhc/tp2/summarize.py results/tpar2.log --brief
```

## 统计约定

每个形状先在每张卡上检查十组不同输入，含正负舍入中点、完全抵消、极小数和数量级不一致的输入。分别对照 HCCL 原位求和后的 mHC 与诊断版 AllGather+mHC 的 eager、图回放结果。再用四组变化的输入检查普通图输出及 Wo_B 局部乘法。按 BF16 或 FP32 位模式比较 residual、y、post、comb、pre，诊断版额外检查求和。

每条路径单图展开 8 次，每轮计时 20 次 replay，10 轮循环轮换先后顺序。单次延迟为每轮两卡事件计时的较大值。表中耗时为 10 轮中位数，配对节省量为逐轮相减的中位数。Wo_B 路径都从 Wo_A 已经产出的 [T,4096] 输入开始，包含一次投影、一次通信和完整的 mHC。原生 Wo_B 微测展示 vLLM 的数据流，未计入 Python 调度开销。

`ar_only_zero` 用恒零缓冲区反复做原位归约，避免测量期间求和溢出。 `ar_copy` 在每次归约前还原输入。 `ag_only` 是两路 AllGather。 `ar_mhc` 与 `ag_mhc` 已有局部结果，后者把 BF16 求和并到 mHC。 `wo_native` 包含 clone、归约、拷回。 `wo_copy` 和 `wo_direct` 分别匹配 adapter 的 copy 和 out。 `wo_ag` 与 `wo_ag_out` 为对应的 AllGather 原型。
