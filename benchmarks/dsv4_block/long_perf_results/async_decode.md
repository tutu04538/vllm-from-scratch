# DeepSeek V4 纯 decode 异步调度与 004 长测

NSSL-5090X8，8×RTX 5090，2026-12-07。基础提交 00d71af，包含 C4 稳定 top-k。两组均使用官方 DeepSeek-V4-Flash-0731、TP4 × DP2、EP8、Marlin、Triton mHC、Sequence Parallel、FP8 KV、TP/EP BF16 归约、10,600 页及每副本 2,048 prefill token budget。该轮通过命令行显式设置了两项 BF16 归约。自研进程通过 isolated.py 阻止加载 vLLM。

## 实现

生成入口和 004 服务默认使用 BF16 做 EP、TP 归约，并开启纯 decode 异步调度。可独立使用 `--ep-reduce-dtype fp32`、`--tp-reduce-dtype fp32` 和 `--no-async-scheduling`，也可用 `--async-scheduling` 显式开启。异步模式复用项目的 AsyncScheduler 占位计数，最多保留一个未提交结果的旧计划。下一步按请求 ID 从上一步的 GPU 采样行取真实 token。GPU 写入、图回放和采样结果到固定页主存的复制按流排序，通过 CUDA event 取回前一步结果。CPU 批宽协调和服务控制消息走 Gloo，模型 TP/EP 仍走 NCCL。prefill 和混合批同步返回，已知长度边界同步结算。到达、取消、页紧张及运行中遇到 EOS/stop 的请求按在途工作的完成状态结算和回收。

## 逐 token 校验

固定到达次序与两副本负载后，35 条完成请求的 1,269 个 token 和结束原因完全一致，另有 1 条取消请求的 10 个已发出 token 完全一致。测试包括分块 prefill、先后到达、取消后复用 ID、显式 stop、不同长度和空副本。DP0、DP1 所有 TP rank 独立校对，页池完全归还。每卡计数到 90 次在结算旧步前提交新步。

两轮 HTTP 长测均保存了全部输出。逐请求整串完全一致 256/256，首 token 一致 256/256，分配到相同 DP 副本 256/256。

## 性能

004 seed42 固定 256 条请求，132,020 个输入 token、1,036,617 个输出 token，忽略 EOS。每组先完成标准短负载预热，再独占八卡运行一次 HTTP 长测。总吞吐为完整输出数除以客户端整批墙钟。图前后在同一 CUDA 流记录 event，延后读取，沿用前次诊断脚本和两次 rank 0 trace。图内及图间数据取 rank 0 长测第 200–8,000 个图步的均值。vLLM 引用同机同负载之前的实测。自研图覆盖 LM head 和采样，vLLM 图仅覆盖模型前向。

| 引擎 | 输出 tok/s | 墙钟 s | 平均 TTFT s | 平均 TPOT ms | 图内 ms/步 | 图间 ms/步 |
|---|---:|---:|---:|---:|---:|---:|
| 自研同步 | 3,210.4 | 322.90 | 5.55 | 48.45 | 32.60 | 5.69 |
| 自研异步 | 3,643.7 | 284.49 | 5.61 | 42.71 | 32.85 | 0.71 |
| vLLM 异步 | 3,783.1 | 274.01 | 5.56 | 41.19 | 31.21 | 1.23 |

自研图间隔减少 4.98 ms/步。此前 5.72 ms 的参照来自保留旧 C4 的冻结快照。当前同分支两组的端到端吞吐变化为 +13.5%，异步整轮节省 38.40 s。相对 vLLM 同机未插桩最快纪录 3,786.5 tok/s，自研异步达到 96.2%。

两组自研各走 8,205 个服务步，其中 8,169 步命中 decode 图，均无 KV 抢占。相对同样插桩的 vLLM，当前异步自研整轮多用 10.49 s。rank 0 的图内加图间平均步时为 33.56 / 32.44 ms。自研缩短图间隔后，两端的图覆盖范围仍有差异。

A/B 之后为小 token budget 增加了保护：若本步只调度了部分 running 请求，先结算在途计划。这两轮的全部纯 decode 图步都覆盖本地全部 running 请求，保护条件命中 0 次。最终文件另外重跑八卡逐 token 回归。

## 默认值与手动回退验收

不传调度和归约参数的八卡逐 token 回归与显式配置 BF16 的上轮结果在全部八个 rank 上一致。003 的 43 层模型、全部 19 个图档位和请求生命周期验收分别用默认配置及 `--ep-reduce-dtype fp32 --tp-reduce-dtype fp32 --no-async-scheduling` 通过。生成命令、004 服务和 003 入口分别检查了独立覆盖 EP、TP 和调度的参数组合。调度及缓存回归共 18 项通过，验收日志位于 `/data/syh/infra/stage1/dsv4-defaults-Zrj65e`。

本报告的吞吐表引用此前的 004 A/B。切换默认值后再次核对了两臂保存的 256 条完整输出，共 1,036,617 个 token。[长测指标与逐 token 校验摘要](async-decode-summary.json)

## 复核

八卡原始目录为 `/data/syh/infra/stage1/dsv4-async-ARKYki`，包含 `correct/rank-*.json`、两轮完整 SSE token、逐卡 CUDA events、服务端调度记录、`http-parity.json` 及 `ab-summary.json`。固定顺序的正确性用例在 `benchmarks/dsv4_block/check_async_decode.py`。两轮 A/B 使用 `benchmarks/dsv4_block/perf_server.py` 和 `perf_client.py --full-token-ids --runs warmup long`，参数见每组的 `command.txt`。
