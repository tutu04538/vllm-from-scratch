# DeepSeek V4 长测吞吐优化

目标是 NSSL-5090X8 上 vLLM 0.28.0 的 **3,786.5 tok/s**。两边使用 004 的 seed42 长负载、同一权重、256 请求和 1,036,617 个输出 token。自研使用 TP4 × DP2、EP8、Marlin、Triton mHC 与 Sequence Parallel，预算 2,048，固定 10,600 个逻辑 KV 页。

## 复用 attention 元数据

一个 `PagedBatch` 只服务一次模型前向。各层复用相同的 positions 和页表，所以缓存 C4/C128 compressor 目标 slot，以及无需读取层内分数的静态稀疏索引。C4 长上下文的动态 top-k 继续按层选取。

在八卡固定 4,096 上下文、每副本 batch 56、128 的单变量实验里，仅复用元数据让 GPU 图回放 p50 分别下降约 **0.99、0.97 ms**。batch 56 的一步 trace 少 756 次 ATen elementwise kernel 活动。两档固定输入的 greedy ID 一致。实验记录在 `/data/syh/infra/stage1/dsv4-decode-attribution-GGk48o`。
