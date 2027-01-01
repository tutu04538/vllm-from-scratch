# MRV2 采样与 One-Hot 投机验证

## 从哪里读起

1. `v1/worker/gpu/model_runner.py` 的 `sample()` 选出需要 logits 的 hidden states，统一进入 `Sampler.sample_batch()`。本轮是否有草稿由输入决定。下一轮的 DSpark 开关和 K 留在 `sample_tokens()` 的 propose 阶段。
2. `v1/sample/sampler.py` 的 `sample_packed()` 跳过整批非最终 prefill。纯 greedy 走 TP Argmax，有草稿时再用一个 Triton kernel 找首次不匹配。其他批次统一调用 `tp_sample_packed()`。
3. `v1/sample/metadata.py` 的 `SamplingMetadata.build()` 用 CPU 已知的参数选择各 TP rank 一致的通信顺序。GPU 上每个请求一个 program，读取请求槽位表并展开实际 logits 行。非最终 prefill 在混合批中仍有一行占位，结果被屏蔽。
4. `kernels/fused_rejection_sample.py` 做分片归约和显式接受判断。`get_num_sampled_and_rejected()` 统一计算最终计数，随后走原有的异步复制和 `post_update()`。

`rejection_sampler.py` 保留通用验证参考和旧接口。生产路径不使用逐请求 Python 循环或从 GPU 回读接受结果。

## 一行 logits 对应什么

若本轮 K 为 `[3, 0, 1]`，则 `cu_num_logits = [0, 4, 5, 7]`。对区间 `[lo, hi)`，共有 `hi-lo-1` 个草稿。第 r 行预测下一 token，草稿取自 `input_ids[logits_indices[r+1]]`。最后一行没有草稿，使用 -1 作为标记。K 为零时该行就是普通采样。

随机验证以过滤、归一化后的目标概率 p(d) 接受确定性草稿 d。拒绝时使用排除 d 的 Gumbel-Max 候选。所有草稿均接受时使用最后一行的完整候选。首个拒绝之后的行不会提交。只对输出 token ID 做矩形打包，消费者只读取 `num_sampled` 范围内的数据。

## 采样与通信

- 温度低于 `SamplingParams.is_greedy` 阈值的请求忽略随机过滤参数。参数表中的温度、Top-P 和 Min-P 保留 FP64，避免把 0.8 等阈值提前舍入到 FP32。
- 先按全局第 k 大分值过滤 Top-K，保留边界同分项。每个 rank 最多贡献本批最大 top_k 个本地分值，k 很大时通信可能达到全词表规模。
- BF16 Top-P 使用全局最大值、256 桶 FP64 粗直方图和 256 桶 INT32 细计数。相同分值按全局 token ID 升序处理。Min-P 基于全局最大值。非 BF16 的 Top-P 兼容路径分块聚合和稳定排序。
- 融合验证的最终 All-Gather 每行每 rank 提交 7 个 FP32，分别为局部最大值、移位指数和、草稿分数、完整候选分数与 ID、恢复候选分数与 ID。上面的过滤通信额外计算。

## 请求级随机数

调度器创建 Request 时确定一次随机键。显式 seed 保留 64 位，未指定 seed 的随机请求在调度端分配随机键。所有 TP worker 收到相同键，抢占重算沿用原键。相同的显式 seed 和相同位置会使用相同的随机数。

Philox 的 64 位计数器按如下方式编码。

```text
(position << 26) + (stream << 24) + global_vocab_id
position = seq_lens[req] - (hi - 1 - row)
```

position 是整条序列中即将生成的 token 的绝对位置。stream 0 用于普通或 bonus，1 用于恢复，2 用于接受判断（最后一项固定为 0）。被丢弃的推测行不会推进任何可变 RNG 状态。词表大小必须小于 2^24。

RNG 独立性不保证不同浮点执行路径的 logits 一致。新算法不复现旧 PyTorch Generator 的逐 token 序列，且改变 K 可能改变某个位置承担的采样角色。

## 回归测试

在项目根目录激活 GPU 环境并设置 `PYTHONPATH=.` 后执行。

```bash
python tests/phase2/test_mrv2_input_and_post_update.py
python tests/phase2/test_prefix_caching.py
python tests/phase4/test_tp_radix_sampling.py
python -m torch.distributed.run --standalone --nproc-per-node=4 tests/phase4/test_tp_radix_sampling.py
python tests/phase3/test_dspark_mrv2_e2e.py
```

最后一项需要本地模型权重，使用目标模型第 0 层和三阶段 DSpark 草稿模型。TP1/TP4 采样测试使用合成 logits，检查边界、分布、请求换序、随机数高位和异步输出寿命。
