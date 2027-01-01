# CUDA Graph 回放写入已释放的 FlashInfer LSE 地址

**状态　LSE 地址失效已修复，单卡地址回归通过。** 修复前基线为 `64d2fb7`。修复仅涉及 Attention 的缓冲区生命周期，MoE 汇总的数值非确定性仍单独跟踪。

## 触发路径

[DeepseekV4Attention](../dsv4_vllm/model_executor/models/deepseek_v4/attention.py) 的每层 Attention 共用同一个 FlashInfer Runner 处理该层的 Prefill 与 Decode。FlashInfer 0.6.18 的 `_SparseMLAPagedAttentionRunner` 会将归一化所需的 log-sum-exp（LSE）写入 FP32 缓冲区，即使调用方没有要求返回 LSE。

1. 旧实现只给 Runner 传入 device。跳过显存 profiling 后，[图管理器](../dsv4_vllm/v1/worker/gpu/cudagraph_utils.py) 在捕获前先预热 Decode。此时创建的 LSE 张量位于捕获外，后续图记录它的写入地址。
2. 单卡测试用 16 行、64 个本地头捕获图，LSE 为 4096 字节。随后 16 条请求各输入 4 个 token，64 行 Eager Prefill 使 `_get_out_lse` 换成 16384 字节的新张量。
3. 原空间可被分配器复用。旧图回放时不再调用 Python 的缓冲区选择逻辑，仍向捕获时的地址写入。若此地址已分配给其他活跃张量，就可能静默覆盖数据。同步无法更新图内指针。

[显存 profiling](../dsv4_vllm/v1/worker/gpu/memory_profiler.py) 通常在捕获前按 Prefill 预算执行一次前向，可能提前分配够大的 LSE。显式指定 `--blocks` 或测试直接调用 `worker.initialize_cache(256)` 会跳过这一步。按从大到小的顺序捕获 Decode 图只覆盖 Decode 桶，不能保证容纳后来的 Prefill。

## 修复与容量

在每层初始化时显式传入 `max_num_tokens` 和 `max_num_heads`。后者为本地注意力头数。前者取调度器的批次 token 上限、序列数上限与 16 的最大值，再向上对齐至 2 × TP，与 worker 的 TBO 缓冲区容量一致。该范围覆盖小批次的 16 行 Eager 桶以及按 TP 对齐的 profiling 输入。后续调用只取同一块存储的视图。

以 43 层、TP4、每卡 16 头、最大 2048 行为例，每卡 LSE 总容量为 `43 × 2048 × 16 × 4 = 5.375 MiB`。这是总容量，原本就会跑大批次 profiling 的配置通常也会达到这个容量。若要提高运行期上限，须在重新分配相关缓冲区后重新捕获图，不能让旧图继续引用已经替换的空间。

## 回归与证据

在单张 RTX 5090 上加载 DeepSeek-V4-Flash-0731 的第 0、2、3 层，使用 SM120 FP4，调度预算 256 行。每次 Decode 之前恢复三个 KV 池。分别保留 24 次独立 argmax 得到的 GPU 张量并立即复制到 CPU，后续对比每一份 GPU 结果和它自己的历史副本。直接保存图的静态输出会被下一次回放正常更新，不能用作这个判据。

| 启动方式 | 捕获至 Prefill 后的每层 LSE 大小 | 被后续回放改写的独立 GPU 张量 |
|---|---:|---:|
| 修复前，跳过 profiling | 4 → 16 KiB | 9/24 |
| 修复前，先 profile 256 行 | 64 → 64 KiB | 0/24 |
| 修复后，跳过 profiling | 64 → 64 KiB | 0/24 |
| 修复后，先 profile 256 行 | 64 → 64 KiB | 0/24 |

修复前被改写的 9 份张量的起始地址全部落在旧 LSE 范围内。修复后两种启动方式下三层地址均保持不变。该探针主动延长了输出张量生命周期，9/24 不代表线上出错率。此前的八卡运行是否受到影响尚未验证。

在仓库根目录、已激活的项目环境中，选择一张空闲 GPU 运行以下回归。

```bash
PYTHONPATH=. python benchmarks/isolated.py tests/phase4/test_phase4_optimizations.py
PYTHONPATH=. python benchmarks/isolated.py tests/phase3/test_dspark_mrv2_e2e.py
```

[三层测试的共享步骤](../tests/phase4/decode_parity.py) 在执行 Prefill 前后只记录每层 LSE 的整数地址，不持有旧 Tensor。旧实现会在回放前触发 `Prefill replaced a captured LSE buffer`。新实现保持地址不变并继续检查实际回放次数。此断言不依赖分配器恰好复用旧地址。独立的 DeepGEMM Eager 测试没有已捕获的地址，跳过此断言。

本次 Marlin 三层回放和 DSpark 多桶、混合批次测试通过。SM120 FP4 的两种配置均通过地址断言，但独立的基线与优化配置数值对比仍失败（14/16 个 token 匹配，隐藏状态 RMS 0.006871，阈值 0.005）。本次未改动求和逻辑或放宽阈值。关于专家并行求和的另一个问题，见 [SM120 FP4 与 DeepGEMM 重复性排查](sm120_fp4_reproducibility.md)。
