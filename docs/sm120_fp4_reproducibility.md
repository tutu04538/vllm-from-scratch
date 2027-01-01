# SM120 FP4 与 DeepGEMM 三层推理重复性排查

**当前状态**　已修复 LSE 缓冲区生命周期问题，并在 `sm120_fp4` 的两个计算路径及去重 All2All 返回阶段使用固定顺序归约。独立 `deep_gemm` 后端的 `index_add_` 未改动。历史实验与修复后的测试分开记录。

## 集成后的执行路径

- M16 计算时，SwiGLU 已读完第一个 GEMM 输出，第二个 GEMM 在同一工作区按原始路由槽独占写入加权 BF16 值。容量按两次 GEMM 所需宽度的较大值分配。每个输出元素有唯一写者，按 Top-K 槽号顺序累加到 FP32，最后转 BF16。非本地与无效槽可能保留旧值，归约时跳过，不清零整个工作区。
- 混合 DeepGEMM Prefill 在 `fast_align_local` 内直接记录原始路由槽对应的补齐后行号，非本地槽写 -1。第二次 GEMM 后按原始槽号读取结果。保留每个加权贡献转 BF16 的舍入步骤，再以 FP32 顺序累加。
- 去重 All2All 的元数据核同时生成每个 token 在各目标 rank 上的返回行号。未发送的位置为 -1。返回表随单次调用保存到 finalize，按 rank 顺序读取并以 FP32 累加，取代重复下标的 `index_add_`。无本地发送时仍参加通信。整数计数与分桶仍使用原子操作，线程到达顺序不决定浮点归约顺序。

固定的是同一输入、相同路由和并行布局下的求和顺序。跨 rank 的局部结果有 BF16 舍入，变更拓扑、批次或后端不保证得到相同数值。测试中的重复一致也不能替代模型质量评估。

### 集成回归

- `tests/phase4/test_ordered_moe.py` 覆盖非本地旧槽、CUDA Graph 重放、反向索引和去重返回映射。映射分别按 2、4、8、16 个 rank 在单卡验证，包含全部无效和重复目标。参考值以离散槽位按顺序显式计算。
- `tests/phase4/test_sm120_fp4_moe.py` 在单卡使用真实第 3 层权重检查 M=64 与 M=3072 的重复性。三层模型同一配置重复 4 次，要求贪心输出和 BF16 隐藏状态逐位相同。原有跨配置验收标准未变。本次 SM120 基线和融合配置 16/16，RMS 0。与独立 DeepGEMM 对照为 15/16，RMS 0.008847。
- `benchmarks/check_ep8.py --check-repeats 20` 在 TP2 × DP2 × EP4 的真实权重上覆盖均匀、热点、偏载和单目标 rank。各路径与自身首次输出逐位比较，包含零接收、零发送分支。
- `tests/phase4/test_ordered_worker.py` 用 4 卡真实第 0、2、3 层重复运行 Prefill 和一步 CUDA Graph Decode，覆盖 32/32、1024/1024、1536/16、2048/2048、2048/16，最后再回到 32/32。每组 5 次输出 token 与隐藏状态一致。
- 正式集成时只有 4 张空闲卡，尚未重新验证集成版的 8 卡全模型性能与重复性。先前的 8 卡原型结果只作为设计依据。

### 复现

在仓库根目录的项目环境下运行。将设备列表设置为空闲卡。Worker 测试默认加载三层，8 卡运行时可加 `--full-model`。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 NCCL_IB_DISABLE=1
python -m pytest -q tests/phase4/test_ordered_moe.py tests/phase4/test_moe_fill_efficiency_dispatch.py
python benchmarks/isolated.py tests/phase4/test_sm120_fp4_moe.py

ep=4
run=(python -m torch.distributed.run --standalone --nproc-per-node="$ep")
"${run[@]}" benchmarks/check_ep8.py --ep-size "$ep" --seed 1708 \
    --check-repeats 20 --rows 64 256 1024 1536 2048 3072 4096 --rounds 2 --iters 4
"${run[@]}" tests/phase4/test_ordered_worker.py /data/syh/models/DeepSeek-V4-Flash-0731 \
    --ipc-dir "$(mktemp -d)" --max-model-len 4096 --blocks 1024 --moe-backend sm120_fp4 \
    --fuse-mhc-fp8 --enable-fp8-comm --enable-prefill-a2a --ep-reduce-dtype bf16 --tp-reduce-dtype bf16
```

## 修复前的诊断记录

同样的提示词、权重和贪心参数在本项目的两条 MoE 路径上都可能生成不同 token。第一个不稳定的计算环节是加权专家结果的并行求和。独立的 CUDA Graph 写入问题见 [LSE 地址失效与修复](cudagraph_lse_lifetime.md)。

### 历史实验范围

在 NSSL-5090X8 的单张空闲 RTX 5090 上运行，PyTorch 2.13.0+cu130，FlashInfer 0.6.18。仓库基于 `a797448` 及已有工作区改动。使用 DeepSeek-V4-Flash-0731 的第 0、2、3 层真实权重，单卡 256 个专家，每个 token 路由到 6 个专家。TP=DP=1，EP、序列并行、异步调度、FP8 通信和融合 mHC-FP8 均关闭。

复用 `tests/phase4/decode_parity.py` 中的请求构造，16 条请求各输入 4 个 token，温度为 0，忽略 EOS，生成两个 token。模型每组加载一次。分别重复完整 Prefill + Decode，以及固定一批 Decode 输入并在每次前向前还原 main、aux、c128 三个 KV 池。独立 deep_gemm 使用现有 contiguous Eager 路径。主实验每轮立即保存 CPU 结果，用字节摘要及逐元素差异比较。另用显存探针对比 GPU 张量与即时 CPU 快照。

### 1. 先排除旧图误写，再观察求和差异

保留 24 次独立 argmax 得到的 GPU 张量，每次用 CPU 副本检查后续回放有没有改写它。SM120 的四组对照如下，表中的种数按整批计算，均为本次观测。

| LSE 分配 | MoE 求和 | 被后续回放改写的 GPU 张量 | 即时隐藏状态种数 | 即时贪心 token 向量种数 |
|---|---|---:|---:|---:|
| 动态增长 | 原始 BF16 原子 | 9/24 | 24 | 6 |
| 动态增长 | 固定 BF16 顺序 | 9/24 | 1 | 1 |
| 提前分配 | 原始 BF16 原子 | 0/24 | 24 | 7 |
| 提前分配 | 固定 BF16 顺序 | 0/24 | 1 | 1 |

**修复前的显存问题。** `dsv4_vllm/model_executor/models/deepseek_v4/attention.py` 创建 FlashInfer 的 `_SparseMLAPagedAttentionRunner` 时仅传 device。当前安装版的 `flashinfer/mla/_sparse_mla_sm120.py::_get_out_lse` 在容量不足时替换内部 FP32 输出缓冲区。16 行 Decode 捕获时每层为 4096 字节，64 行 Prefill 使其扩容到 16384 字节。旧图仍持有此前的写地址，分配器可以将这块空间交给其他张量。

原始路径中被改写的 9 份张量全部位于旧 LSE 地址范围，其余 15 份未变。固定求和后仍复现。预先按测试最大行数 256 和本地注意力头数分配，地址保持不变。此探针刻意延长 GPU 输出生命周期以触发地址复用，9/24 不能解释为线上请求错误率。这个问题与 MoE 后端无直接绑定，此次独立 DeepGEMM 测试走 Eager，无旧图回放。

当前实现已在每层初始化时预分配 LSE，覆盖批次 token 上限、序列上限、16 行小批次桶与 TP 对齐。地址稳定性与数值确定性分别验证。

### 2. 数值差异从哪里开始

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

### 3. 当时的结论边界与处理顺序

1. 修复后复测有无显存 profiling 两条路径，三层 LSE 地址均未变化，分别有 0/24 份独立 GPU 输出被改写。完整 43 层八卡服务仍待验证。
2. 若要求可复现，建议为两条路径设计按 token 和固定路由槽位顺序归约的实现，优先评估 FP32 累加后一次转换。此次固定顺序仅用于单卡诊断，未处理分布式专家缺失、通信归约次序或性能开销。单独提高原子加法的精度不能保证确定性。
3. 在完整 43 层、多卡、生产 batch 和真实语料上另做精度、吞吐及显存回归。三层合成样本中的翻转数量不能外推为实际模型错误率，稳定输出本身也不证明数值更准确。

## 原始问题背景

最初在移除 Decode TBO 前后的代码上都观察到非确定性。旧测试中 SM120 基线和优化配置之间的隐藏状态 RMS 曾为 0.007006 或 0.005907，超过测试阈值 0.005。这两个数同时涉及不同配置，不能用作同一配置重复运行的误差。此次未改动阈值。
