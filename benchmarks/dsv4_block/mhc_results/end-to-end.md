# DeepSeek V4 mHC｜Triton 与 TileLang 八卡端到端对照

在 NSSL-5090X8 使用 8×RTX 5090、官方 DeepSeek-V4-Flash-0731 权重、TP4 × DP2、EP8、Marlin、10,600 个 64-token KV 页和同一组 decode CUDA Graph 档位。使用当前 mHC 改动的同一份代码快照，模型、KV、请求、客户端与调度器相同，启动时分别设 `MINIVLLM_MHC_BACKEND=tilelang` 与 `triton`。Sequence Parallel 独立工作树的代码未纳入这次对照。实际顺序为 Triton 后 TileLang。

短测每组先完整预热一次，再跑三轮。256 并发，每条输入 128、输出 256 token。长测使用 004 的 seed42-256.json，256 条请求合计 132,020 个输入、1,036,617 个输出。两组均完成全部请求，错误为零。客户端统计包括请求调度、prefill、decode 和 SSE。TTFT 从发送到首 token，TPOT 为每请求首末 token 间隔除以后续输出 token 数。

## 端到端指标

短测每个指标取三轮中位数。TTFT 用秒，TPOT 用毫秒。

| 负载 | 指标 | TileLang | Triton | Triton 变化 |
|---|---|---:|---:|---:|
| 短测 | 输出 tok/s | 2,581.3 | 2,657.8 | +3.0% |
| 短测 | 平均 TTFT s | 4.666 | 4.334 | -7.1% |
| 短测 | p95 TTFT s | 9.527 | 8.958 | -6.0% |
| 短测 | 平均 TPOT ms | 73.32 | 72.29 | -1.4% |
| 短测 | p95 TPOT ms | 81.91 | 79.81 | -2.6% |
| 短测 | 总墙钟 s | 25.39 | 24.66 | -2.9% |
| 长测 | 输出 tok/s | 2,271.3 | 2,285.5 | +0.6% |
| 长测 | 平均 TTFT s | 17.955 | 17.089 | -4.8% |
| 长测 | p95 TTFT s | 38.436 | 36.652 | -4.6% |
| 长测 | 平均 TPOT ms | 68.31 | 67.94 | -0.5% |
| 长测 | p95 TPOT ms | 92.90 | 91.10 | -1.9% |
| 长测 | 总墙钟 s | 456.40 | 453.56 | -0.6% |

## 重复性、调度与输出

| 短测轮次 | TileLang tok/s | Triton tok/s | TileLang 平均 TTFT s | Triton 平均 TTFT s | TileLang 平均 TPOT ms | Triton 平均 TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| short1 | 2,581.3 | 2,657.8 | 4.673 | 4.357 | 73.32 | 71.75 |
| short2 | 2,542.8 | 2,625.8 | 4.614 | 4.334 | 75.48 | 73.48 |
| short3 | 2,599.3 | 2,661.7 | 4.666 | 4.297 | 73.05 | 72.29 |

TileLang 组设备显存峰值 27.40 GiB/卡，长测最少剩 5,523 个逻辑页，抢占 0 次。

Triton 组设备显存峰值 27.40 GiB/卡，长测最少剩 5,523 个逻辑页，抢占 0 次。

- short1 的首 token 有 256/256 条请求一致，前 16 个 token 有 256/256 条一致。
- short2 的首 token 有 256/256 条请求一致，前 16 个 token 有 256/256 条一致。
- short3 的首 token 有 256/256 条请求一致，前 16 个 token 有 256/256 条一致。
- long 的首 token 有 255/256 条请求一致，前 16 个 token 有 223/256 条一致。

输出核对覆盖客户端首 token 和前 16 token。等预算 greedy 自由生成发生首处分歧后，后续历史也会改变。单卡 mHC 数值检查覆盖 1、16、56、128、256 个 token 行，并通过已有的三层后端 dispatch 检查。

代码快照基于 `6eac2e503dba508b2d169b3387ae0972921243f9` 加当前尚未提交的 mHC 文件。

服务器上的运行目录为 `/data/syh/infra/stage1/dsv4-mhc-e2e-x2IIcI`。原始请求日志、逐步调度、显存、启动命令和源码指纹用于复核。
