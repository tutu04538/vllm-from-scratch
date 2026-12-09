# 001 单卡真实 decoder block 验收

八卡单层见 [002](002.md)，43 层连续生成与 CUDA Graph 的验收和复跑命令见 [003](003.md)。同机固定短负载和 seed42 长负载的吞吐、TTFT、TPOT、KV 容量对照与复现命令见 [004](004.md)。显存布局、自动定容和优化前后实测见 [005](005.md)。Triton mHC 默认后端、TileLang 回退与八卡对照见 [mHC 后端](mhc_results/README.md)。 八卡 Sequence Parallel 的开关、端到端与任务得分见 [Sequence Parallel](sequence_parallel_results/README.md)。 256 与 2,048 的预填调度预算对照见 [prefill token budget](prefill_budget_results/README.md)。 逐项追平 vLLM 的记录见 [长测吞吐优化](long_perf_results/README.md)。 八卡 DSpark 投机解码实现、优化与验收见 [DSpark 验收](dspark_report.md)。

2026-12-02 在 NSSL-5090X8 的一张 RTX 5090 上完成。使用 DeepSeek-V4-Flash-0731 官方权重，revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062`。环境为 vLLM 0.28.0、FlashInfer 0.6.18、PyTorch 2.13.0+cu130、驱动 590.44.01。仓库分支为 `5090-dpsk-0731`。

当前工作树已将 001 运行路径迁移为独立实现，八卡复验、依赖来源和最终环境见 [002 八卡验收](002.md)。下表记录首次 001 验收。

## 比较的是哪两个 block

自研入口在 `minivllm/models/deepseek_v4/block.py`。它按原始层号只加载一个 block 的官方权重，组织 mHC、attention、router、共享专家和 256 个 MXFP4 路由专家，管理每个请求的 KV、压缩状态和追加位置。attention 的 FP8 投影走 DeepGEMM，稀疏 MLA 走 FlashInfer SM120，专家经 repack 后走 grouped Marlin。当前版本使用仓库内的 mHC、压缩、量化与 Marlin 算子，FP8 矩阵计算和稀疏 MLA 分别使用独立 DeepGEMM 和 FlashInfer。该模块直接接收和返回 BF16 的 `[tokens, 4, 4096]`，可以脱离 vLLM 引擎单独调用。

参考端用 vLLM eager 加载包含官方第 0、2、3 层的缩小模型，将它们依次映射到参考模型内的 0、1、2 层，并相应调整 hash 层数和压缩配置。hook 在层入口物化 mHC 残差，把同一份输入交给参考层和自研层。因此实验能检查给定 hidden states 和历史时的单层行为；这里的深层输入来自三层参考模型。参考端使用 FP8 KV、FP8 indexer KV、Marlin、单卡 64 个 Q 头。

## 实测结果

每层分别运行 3、127、255、257、2,052 token 的 prefill，每次紧跟两步 decode，共 15 次调用、2,704 行，三层合计 45 次调用、8,112 行。下表取最后一轮每层 15 次调用中各项误差的最大值。相对 RMS 为差值的 L2 范数除以参考的 L2 范数。

| 官方层号 | attention / 专家路由 | 整层最大相对 RMS | 最大绝对误差 | 单次调用最大的平均绝对误差 |
|---|---|---:|---:|---:|
| 0 | 滑窗 / token hash | 0 | 0 | 0 |
| 2 | 滑窗 + 4 倍压缩、indexer top-512 / token hash | 0.6716% | 0.010376 | 0.0007190 |
| 3 | 滑窗 + 128 倍压缩 / 打分选 top-6 | 0.00168% | 0.001953 | 6.28e-9 |

- **稀疏索引与 KV。** 两种压缩层的每一行都对比了有效位置集合，差异为零。每次调用另取最后一个 query，将参考的物理页地址映射回请求内 slot，核对可见滑窗和压缩 KV 的 payload 与有效 scale，共 3,916,594 字节，差异为零。SWA 每物理页 64 行，外层 block 为 256 tokens，C4、C128 每压缩页分别有 64、2 行，C128 的中间状态按每页 8 行存放。
- **第一处分歧。** 第 2 层在 2,052 token 时首次从 513 个候选选 512 个。最后一个 prefill 行和随后两步 decode 的集合正确，顺序与录制值不同。Q 和上述缓存字节一致，首个观察到的浮点差异出现在 FlashInfer MLA 输出。末行第 512 与 513 名分差分别为 0.000791、0.028965、0.023638。本轮两步 decode 整层相对 RMS 为 0.6716%、0.6640%；此前独立重放观察到最高 1.05%。用另一份缓存，仅替换 indexer 返回顺序，再分别走真实 MLA、投影和 MoE，第 2 层所有 15 次的整层输出均逐元素一致。自研正常入口始终自行选索引。
- **路由与 Marlin。** 全部 8,112 行的专家集合均与参考一致，第 3 层 top-6 与第 7 名的最小分差约 9.54e-7。固定 vLLM 的 FFN 输入、路由权重、专家 ID 和共享分支输出，单独检验自研 Marlin 与参考 FFN，第 0、2 层相对 RMS 为零，第 3 层最大 0.00147%。独立解包六个真实专家，并用 one-hot 输入探测 repack 后的 245,760 个权重值，全部逐值相等。用解包到 BF16 的专家作为参考，单专家、五个 token 命中同一专家、top-6 加权合并的相对 RMS 分别为 0.416%、0.405%、0.449%。
- **增量状态。** 在 4、128、256 边界比较同一段输入的一次 prefill 与前缀加两步 decode，三层中最大相对 RMS 为 2.11%。这是同一框架、同一历史改变分批方式的结果，与上表固定分批对照 vLLM 的口径不同。混合有效长度、含 NaN 的 padding、零有效行和缓存 reset 重用均通过。单卡 eager 入口逐请求处理混合批，KV 按请求预分配；八卡并行、连续调度与生成吞吐属于后续阶段。

## 从已保存的输入重放

在服务器仓库根目录运行以下命令。完整记录位于 `/data/syh/infra/stage1/dsv4-001`。校验程序对无效 slot、错选专家、可见缓存字节不一致、越界误差直接报错。断言阈值与原始实测值可分别在校验代码和 JSON 中查看。

```bash
cd /data/syh/infra/vllm-from-scratch
source ../stage1/tp8-sm120-8heads-fi0618/activate.sh
export MINIVLLM_MHC_BACKEND=tilelang
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0
A=/data/syh/infra/stage1/dsv4-001
M=/data/syh/models/DeepSeek-V4-Flash-0731
B=benchmarks/dsv4_block
R=$(mktemp -d "$A/recheck-XXXXXX")
for l in 0 2 3; do
    python "$B/replay.py" "$M" "$A/oracle" "$R" "$l" || exit 1
    python "$B/check_state.py" "$M" "$A/oracle" "$R/state-$l.json" "$l" || exit 1
done
python "$B/check_experts.py" "$M" "$R/experts.json" 2
```

参考录制工具已归档于服务器的 001 数据目录，并可从提交 `625c114` 的 `benchmarks/dsv4_block/capture_reference.py` 取回。仅重录 vLLM 对照数据时需要它。另建目录，运行以下两条命令后，把重放命令中的 `"$A/oracle"` 换成 `"$R/oracle"`。

```bash
python "$B/prepare_reference.py" "$M" "$R/oracle-model"
VLLM_ENABLE_V1_MULTIPROCESSING=0 python "$A/capture_reference.py" "$R/oracle-model" "$R/oracle"
```

每个 `oracle/<层号>/NNNN.pt` 保存输入、位置、token IDs 和 vLLM 中间张量。以位置 0 开头的文件可以空缓存独立重放，后续 decode 文件须从所属 prefill 开始顺序执行。结果包附有第 2 层最短的一组 prefill 和两步 decode；解压后可用 `python "$B/replay.py" "$M" <解压目录>/sample "$R" 2` 单独复验。

`final/diff-*.json` 是逐次、逐算子的最大/平均绝对误差与相对 RMS，含索引集合、排列、缓存字节和固定顺序对照；`final/weights-*.json` 是按层的 checkpoint 名、源 shard、shape、dtype 与目标映射；`final/state-*.json` 和 `final/experts.json` 是边界及独立专家校验。`paged.log` 记录 vLLM 的后端选择，`final-replay.log` 和 `acceptance.log` 分别记录最终重放和状态/专家验收。
