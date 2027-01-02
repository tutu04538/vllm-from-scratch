# 已知问题｜DSpark 提草稿前筛选请求时的隐式 CUDA 流同步

**状态**　待修复。基线为 `dfc63e7`，PyTorch 2.13.0+cu130。已在 CPU 上复现分支选择，并核对 PyTorch 拷贝路径。尚未测量 GPU 时间线、线上触发频率或吞吐损失。

**触发条件**　DSpark 启用时，同一 DP 副本的本轮 batch 中，部分请求已经可以提草稿，另一些请求还要在下一轮继续 prefill。纯 decode、全部就绪和全部未就绪的批次都绕过这个同步点。

## Worker 在哪里等待

[GPUModelRunner.sample_tokens()](../dsv4_vllm/v1/worker/gpu/model_runner.py#L867-L905) 先在独立流提交采样结果的 D2H，再更新 GPU 请求状态并调用 [DSparkSpeculator.propose()](../dsv4_vllm/v1/spec_decode/dspark_proposer.py#L301-L339)。后者提交草稿 KV 更新后，在启动草稿前向之前执行以下代码。

```python
final_slots = input_batch.idx_mapping.index_select(
    0, torch.tensor(final_pos, dtype=torch.long, device=device)
)
```

`is_final` 是 CPU 上的 NumPy 掩码。每个 decode 请求和本轮完成 prefill 的请求都标记为真。只有 `0 < is_final.sum() < num_reqs` 时才会将位置列表 `final_pos` 传到 GPU。

PyTorch 2.13.0 从 [Python 列表构造 CUDA Tensor](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/csrc/utils/tensor_new.cpp#L425-L455) 时使用 `non_blocking=false`。[CUDA 拷贝实现](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/Copy.cu#L440-L459) 调用 [memcpy_and_sync](https://github.com/pytorch/pytorch/blob/v2.13.0/c10/cuda/CUDAFunctions.h#L79-L108)，使 Worker 主线程等待当前流完成这次 H2D 及排在它之前的工作。即使只传一个索引，等待时间也可能包含尚未完成的目标模型计算、采样和草稿 KV 更新。

这会推迟草稿前向的发射和 `AsyncOutput` 的返回。已提交的输出 D2H 仍有机会与主流计算重叠，调度器也仍能用占位符安排后续请求。CPU 等待多久、GPU 实际空闲多久需要分别测量。

## 最小复现

每个 DP 副本预算 2,048 token，固定 K=3，关闭前缀缓存。用实际的 `AsyncScheduler`、`gather_batch_req_state()` 和 `propose()` 检查分支，替换 KV 更新和草稿前向。下表的就绪掩码按 Worker 排序后的顺序列出，1 表示可以提草稿。

| 请求场景 | 本轮调度 token 数 | 就绪掩码 | 命中该行 |
|---|---|---|---|
| 两条 decode | [4, 4] | [1, 1] | 否 |
| decode + 256 token 提示 | [4, 256] | [1, 1] | 否 |
| decode + 4,096 token 提示 | [4, 2044] | [1, 0] | 是 |
| 两条提示，长度 1,024 和 1,024 | [1024, 1024] | [1, 1] | 否 |
| 两条提示，长度 1,024 和 1,025 | [1024, 1024] | [1, 0] | 是 |
| 单条 4,096 token 提示 | [2048] | [0] | 否 |
| 按顺序提交长度 1,100、900、512 的提示 | [48, 900, 1100] | [0, 1, 1] | 是 |

最后一例中，第三条请求只分到 48 个 token，[排序后](../dsv4_vllm/v1/worker/gpu/input_batch.py#L46-L61) 排在首位。直接截取 `idx_mapping[:2]` 会把未就绪请求选进来，并漏掉一条就绪请求。

## 建议修复与验收

保留全部就绪和全部未就绪的分支。部分就绪时，按同一掩码筛选请求 ID 和 CPU 上的槽位编号，复用 [async_copy_to_gpu()](../dsv4_vllm/v1/worker/gpu/buffer_utils.py#L166-L179) 通过锁页内存异步上传，省去 GPU 上的一次 `index_select`。

```python
final_req_ids = [rid for rid, ok in zip(input_batch.req_ids, is_final) if ok]
final_slots = async_copy_to_gpu(input_batch.idx_mapping_np[is_final], device=device)
```

- 用上表七组输入核对请求顺序、草稿写回槽位和未就绪槽位，覆盖另一 DP 副本仍需参与集合通信的 dummy 路径。
- 预热后用 Nsight Systems 对比修复前后两组 1,024 开头的双提示用例。检查该处的 `cudaStreamSynchronize`、Worker 发射间隔和 GPU 空闲时间，再单独统计真实负载的分支命中率。
- [混合批次的 KV 更新](../dsv4_vllm/v1/spec_decode/dspark_proposer.py#L260-L286) 还会逐请求发射多个小算子。该开销需单独测量。现有 ShareGPT 和 GSM8K 端到端成绩无法量化这两项开销。
