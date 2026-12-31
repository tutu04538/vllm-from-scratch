# SM120 FP4 与 DeepGEMM 三层推理重复性排查

**状态　已定位两项独立问题。诊断实验已完成，推理代码尚未修改。**

同样的提示词、权重和贪心参数在本项目的两条 MoE 路径上都可能生成不同 token。第一个不稳定的计算环节是加权专家结果的并行求和。另有一个独立的 CUDA Graph 地址失效问题，可能覆盖其他仍在使用的 GPU 张量，建议优先修复。

## 实验范围

在 NSSL-5090X8 的单张空闲 RTX 5090 上运行，PyTorch 2.13.0+cu130，FlashInfer 0.6.18。仓库基于 `a797448` 及已有工作区改动。使用 DeepSeek-V4-Flash-0731 的第 0、2、3 层真实权重，单卡 256 个专家，每个 token 路由到 6 个专家。TP=DP=1，EP、序列并行、异步调度、FP8 通信和融合 mHC-FP8 均关闭。

复用 `tests/phase4/decode_parity.py` 中的请求构造，16 条请求各输入 4 个 token，温度为 0，忽略 EOS，生成两个 token。模型每组加载一次。分别重复完整 Prefill + Decode，以及固定一批 Decode 输入并在每次前向前还原 main、aux、c128 三个 KV 池。独立 deep_gemm 使用现有 contiguous Eager 路径。主实验每轮立即保存 CPU 结果，用字节摘要及逐元素差异比较。另用显存探针对比 GPU 张量与即时 CPU 快照。

## 1. 先排除旧图误写，再观察求和差异

保留 24 次独立 argmax 得到的 GPU 张量，每次用 CPU 副本检查后续回放有没有改写它。SM120 的四组对照如下，表中的种数按整批计算，均为本次观测。

| LSE 分配 | MoE 求和 | 被后续回放改写的 GPU 张量 | 即时隐藏状态种数 | 即时贪心 token 向量种数 |
|---|---|---:|---:|---:|
| 动态增长 | 原始 BF16 原子 | 9/24 | 24 | 6 |
| 动态增长 | 固定 BF16 顺序 | 9/24 | 1 | 1 |
| 提前分配 | 原始 BF16 原子 | 0/24 | 24 | 7 |
| 提前分配 | 固定 BF16 顺序 | 0/24 | 1 | 1 |

**显存问题。** `dsv4_vllm/model_executor/models/deepseek_v4/attention.py` 创建 FlashInfer 的 `_SparseMLAPagedAttentionRunner` 时仅传 device。当前安装版的 `flashinfer/mla/_sparse_mla_sm120.py::_get_out_lse` 在容量不足时替换内部 FP32 输出缓冲区。16 行 Decode 捕获时每层为 4096 字节，64 行 Prefill 使其扩容到 16384 字节。旧图仍持有此前的写地址，分配器可以将这块空间交给其他张量。

原始路径中被改写的 9 份张量全部位于旧 LSE 地址范围，其余 15 份未变。固定求和后仍复现。预先按测试最大行数 256 和本地注意力头数分配，地址保持不变。此探针刻意延长 GPU 输出生命周期以触发地址复用，9/24 不能解释为线上请求错误率。这个问题与 MoE 后端无直接绑定，此次独立 DeepGEMM 测试走 Eager，无旧图回放。

建议在构建 attention runner 时传入 `max_num_tokens=max(sc.max_num_batched_tokens, sc.max_num_seqs)` 和 `max_num_heads=self.heads`，并确保所有实际输入行数（含 padding）不超过预留上限。可选补丁的验证情况见下文。上线前仍需复测多桶、混合批次、显存预算与多卡。

## 2. 数值差异从哪里开始

逐层记录 MoE 输入 x、路由权重、专家 ID 和 routed output。相同的 16 轮 Eager 前向中，第 0 层上述三个输入各只有一种取值。SM120 的 Prefill 和 Decode 输出各出现 16 种结果，独立 DeepGEMM 分别出现 10、11 种。后续层输入和路由可能随之变化。

**SM120 小批量。** `dsv4_vllm/model_executor/layers/fused_moe/experts/sm120_fp4.py::_apply_decode_sm120` 将第二次 GEMM 和加权汇总融合。在 `dsv4_vllm/csrc_sm120_w4a8/sm120_mxfp4_w4a8.cu` 的 OUT_MODE=1 分支中，不同专家向相同 token 行执行 `red.relaxed.gpu.global.add.noftz.bf16x2`。原子加法保留更新，但并行到达顺序会变化，BF16 逐次舍入会改变结果。

- 冻结第 0 层 16 行 Decode 的第二次 GEMM 输入，包括排序结果、激活、量化尺度和权重。执行 32 次原始汇总得到 32 种输出，最多有 608/65536 个元素与首轮不同。
- 使用同一 CUDA kernel，把 out_div 从 6 改为 1，每个加权贡献写入单独的零初始化槽位。12 次输出逐元素一致。按固定槽位顺序逐次 BF16 相加后，三层测试稳定。控制实验没有提高累加精度。
- Eager 下原始 SM120 也会变化。排除 LSE 地址失效后，原始图回放仍能让第 16 个请求在 54639、82087、124155 之间切换。相近或打平的最大 logit 容易改变贪心结果。

**独立 DeepGEMM。** `dsv4_vllm/model_executor/layers/fused_moe/experts/deep_gemm.py::_apply_contiguous` 在第二次 GEMM 后对同一个 token 的多行结果调用 `out_fp32.index_add_(0, v_toks, weighted)`。重复下标上的 FP32 累加也有顺序差异。证据指向本项目的汇总步骤，不能据此认定 DeepGEMM 矩阵乘内核不稳定。

- 第 0 层 16 行 Decode 用固定输入重跑，汇总前的 weighted 连续 8 次相同。冻结 weighted 和 v_toks，只重复 index_add_，96 次 FP32 结果出现 96 种。另做 96 次并转为 BF16，出现 5 种，最多 2/65536 个元素变化。固定求和顺序后 16 次完全一致。
- 原始 16 条提示词重复 40 次，Decode 隐藏状态 4 种，贪心 token 始终相同。固定 KV 的 64 次 Decode 有 2 种隐藏状态。按 token 稳定分组、保持专家排序并依次 FP32 相加后，两项检查的隐藏状态都只有 1 种。
- 扩展到 1024 条规则合成提示，每条重复 4 次，未见 token 变化。再使用 256 批 × 16 条随机合成提示，保留批内顺序，每条输入 4 个 token，生成 2 个 token，每批重复 4 次。原始 DeepGEMM 汇总下，4096 条中有 5 条至少一个输出 token 发生变化（1 条首个 token 已变化，另 4 条仅第二个 token 变化）。同样 4096 条提示、同样每批 4 次，固定 FP32 顺序后观察到 0 条变化。
- 例如从 0 编号的第 89 批中，从 1 编号的第 9 条，四次 Prefill 均为 117465，Decode 依次为 67331、67331、92132、92132。该组使用 CPU Generator，种子为 271828 加批号，按 [10, 100010) 均匀生成形状 [16,4] 的 token ID。

**混合路径。** `sm120_fp4` 大批量 Prefill 切到 DeepGEMM 后由 `dg_unpermute_bf16` 做 BF16 原子汇总。把第 0 层真实 Prefill 输入重复到 1536 行，冻结第二次 GEMM 的输出、排序和权重，仅重跑该汇总，12 次产生 12 种结果。这条路径与独立 deep_gemm 的 FP32 汇总须分别看待。

## 3. 结论边界与处理顺序

1. 优先修复 LSE 生命周期。候选补丁 preallocate_lse.patch 已通过 git apply --check，在临时副本加载并确认 3 层缓冲区地址均不变，24 份 GPU 张量均未被后续回放改写，保持原始原子累加时仍出现 3 种整批贪心结果。补丁没有应用到仓库。
2. 若要求可复现，建议为两条路径设计按 token 和固定路由槽位顺序归约的实现，优先评估 FP32 累加后一次转换。此次固定顺序仅用于单卡诊断，未处理分布式专家缺失、通信归约次序或性能开销。单独提高原子加法的精度不能保证确定性。
3. 在完整 43 层、多卡、生产 batch 和真实语料上另做精度、吞吐及显存回归。三层合成样本中的翻转数量不能外推为实际模型错误率，稳定输出本身也不证明数值更准确。

## 原始问题背景

最初在移除 Decode TBO 前后的代码上都观察到非确定性。旧测试中 SM120 基线和优化配置之间的隐藏状态 RMS 曾为 0.007006 或 0.005907，超过测试阈值 0.005。这两个数同时涉及不同配置，不能用作同一配置重复运行的误差。此次未改动阈值。
