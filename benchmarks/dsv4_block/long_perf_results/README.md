# DeepSeek V4 长测吞吐优化

目标是 NSSL-5090X8 上 vLLM 0.28.0 的 **3,786.5 tok/s**。两边使用 004 的 seed42 长负载、同一权重、256 请求和 1,036,617 个输出 token。自研使用 TP4 × DP2、EP8、Marlin、Triton mHC 与 Sequence Parallel，预算 2,048，固定 10,600 个逻辑 KV 页。

## 复用 attention 元数据

一个 `PagedBatch` 只服务一次模型前向。各层复用相同的 positions 和页表，所以缓存 C4/C128 compressor 目标 slot，以及无需读取层内分数的静态稀疏索引。C4 长上下文的动态 top-k 继续按层选取。

在八卡固定 4,096 上下文、每副本 batch 56、128 的单变量实验里，仅复用元数据让 GPU 图回放 p50 分别下降约 **0.99、0.97 ms**。batch 56 的一步 trace 少 756 次 ATen elementwise kernel 活动。两档固定输入的 greedy ID 一致。实验记录在 `/data/syh/infra/stage1/dsv4-decode-attribution-GGk48o`。

## 省去全真的 Sequence Parallel padding 掩码

批宽整除 TP 度数时，每个 rank 的 token 切片都有真实的批行。只在额外补齐 token 行时生成和应用 SP padding 掩码，保留 runner 对真实请求和空副本的 KV 有效行检查。固定 batch 56、128 的单变量实验分别省 **0.38、0.37 ms**，greedy ID 一致。

这一步与元数据复用一起进入标准 HTTP 服务复测。13 项 CPU 测试和八卡 003 均通过，19 个图档位、空副本、3→4 和 127→128 padding 的 eager 与 graph 验证通过。两个短长测组分别完成全部请求，KV 抢占均为零。以下是 004 的同预算端到端结果。

| 指标 | 优化前 | 两项优化后 |
|---|---:|---:|
| 短测输出 tok/s | 3,800.2 | 3,894.8 |
| 长测输出 tok/s | 2,715.6 | 2,889.9 |
| 长测平均 TTFT (s) | 7.32 | 7.07 |
| 长测平均 TPOT (ms) | 66.33 | 54.86 |
| 长测纯 decode engine step p50 (ms) | 40.74 | 39.53 |
| 长测墙钟 (s) | 381.73 | 358.70 |

长测吞吐提高 **6.4%**，达到 vLLM 参考的 **76.3%**。两次长测的 8,169 个纯图步共省 10.56 秒 engine 时间。剩余的墙钟差额还受混合步和请求发放节奏影响。两轮全部短、长测请求的前 16 个输出 token 一致。逐轮数据、003 日志和汇总保存在 `/data/syh/infra/stage1/dsv4-long-opt-BO2oIJ/metadata`。
