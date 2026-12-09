# DeepSeek-V4-Flash-0731 八卡 DSpark 投机解码实现与性能验收

2026-12-09，NSSL-5090X8（8 × RTX 5090 32 GiB）。基于 `5090-dpsk-0731` 分支（`bf430f5`），使用官方 DeepSeek-V4-Flash-0731 checkpoint 内置的 3 层 `mtp.0/1/2` DSpark 草稿权重与 `markov_head`。

主模型与草稿均运行在 **TP4 × DP2、EP8、Marlin W4A16、FP8 KV、Triton mHC、Triton 主 KV 压缩、Sequence Parallel、BF16 TP/EP 归约** 配置下。默认每轮送验 `K=3` 个贪心候选（原生支持 `1..5`），并在高并发突增时自动退回常规异步 decode（`--dspark-max-batch`）。

## 1. 架构与核心优化

1. **三层 DSpark 草稿网络与滑动窗口缓存**（`minivllm/models/deepseek_v4/dspark.py`）：
   - 仅将目标模型**确认提交**的隐藏层特征（`dspark_target_layer_ids`）写入草稿 ring-buffer 滑动窗口（`sliding_window=128`），避免被拒候选污染回绕槽位。
   - 对 `observe` 和 `propose` 捕获多 batch 档位 CUDA Graph（复用 runner 的 graph pool，配合 pinned host buffer 非阻塞 H2D）。
   - Draft attention 采用 BF16 Tensor-Core `torch.bmm` + FP32 softmax/sink，Draft MoE 启用 `group_ep_all_gather` 与 `shared_expert_stream` 并行。
2. **精确分桶并行验证与独立提交**（`minivllm/engine/deepseek_v4.py`、`dspark.py`、`dsv4_runner.py`）：
   - 移除早期按 `TP=4` 扩展的 `4 → 16` 对齐填充，为 DSpark 自动补充精确验证图档位（如 `K=3` 命中 `4/8/16/32/64`，`K=4` 补充 `5/10/20/40/80`），同时收紧 `collect_draft` 的最大捕获行宽上限。
   - 移除跨请求/跨 DP 的全局 `MIN` 接受长度截断（`align_prefix`），每条请求独立提交完整 `greedy_prefix`，将多 batch 接受率从 `4.9%` 恢复到 `73%–82%`。
3. **异步 Draft Proposal 与低开销控制面通信**（`minivllm/engine/deepseek_v4.py`、`dspark.py`、`benchmarks/dsv4_block/perf_server.py`）：
   - `finish_round` 在 GPU 异步发起 `observe + propose` 并记录 CUDA Event 后立即返回已验证 token 给 HTTP SSE，使 `~1.7 ms` 的草稿推理与流式回包、命令轮询并行重叠，下一轮 `step()` 入口结算结果。
   - DSpark 同步边界的控制面整数归约改走 NCCL（实测 `0.064 ms` vs Gloo `0.706 ms`），`perf_server.py` 的事件汇聚改为 `rank 4 → rank 0` 点对点传输（`0.271 ms` vs 8 卡 Gloo `all_gather_object` `1.502 ms`）；高并发回退普通异步 decode 时继续走纯 CPU Gloo，保持原有异步重叠。
4. **自动显存定容修复**（`minivllm/models/deepseek_v4/model.py`、`minivllm/worker/gpu/dsv4_memory.py`）：
   - 权重加载与 Marlin repack 后主动调用 `torch.cuda.empty_cache()` 释放约 `~850 MiB` 碎片缓存，修复 `size_runner` 在 `utilization=0.94` 下 161-page profile OOM 问题。

## 2. 正确性与数值定位

| 验收项 | 结论 | 说明 |
|---|---|---|
| CPU 单元测试 (`tests/dsv4/test_dspark.py`) | **5/5 通过** | 覆盖 `greedy_prefix` 边界与突增并发回退/恢复状态机 |
| 官方 Draft 前向对齐 (`check_dspark_reference.py`) | **逐 token 一致** | `pos=126, anchor=362`：`K=3` `[782, 4813, 16]`、`K=4` `[782, 4813, 16, 59324]` 均精确匹配 |
| 8 卡强制边界回退 (`check_dspark.py`) | **全通过** | `first / middle / all / eos` 跨 127 压缩边界，`serial` 与 `block` 均精确一致，KV/状态页池 `used == 0` 无泄漏 |
| 8 卡长短上下文回归 (`126/128/512/2048/4096`) | `serial` 5/5、`block` 4/5 | `block` 在 `126/128/512/4096` 逐 token 一致；`2048` 处存在数值近 tie 分歧（见下） |

**`block` 验证 `len=2048` 数值差异根因定位**：
- 在真 FP32 TP/EP 归约下对 `pos=2144`（4-token `packed` vs 1-token `serial`）做逐层、逐算子比对，**Layer 0 全部 4 个 token 的 `att_in / q / mla / att / shared` 误差严格为 `0.000000`**，确认多 token SWA、C4/C128 压缩与因果掩码无逻辑缺陷。
- 差异来源于批大小非不变性（batch-size non-invariance）：
  1. 默认 BF16 归约下，token 落到不同 TP shard 改变 NCCL `reduce_scatter` 环规约顺序，Layer 0 `att` 即产生 `0.03125`（`rel_rms = 0.323%`）BF16 舍入差；
  2. 即使开启真 FP32 归约，W4A16 Marlin MoE 在 `M=1` 与 `M=4` 间仍有 `0.00024–0.0039`（1–2 ULP）差异。
- 微小 ULP 差经 43 层离散 MoE top-6 与 C4 top-512 路由放大，在 `len=2048` 第 78 个输出位置翻转了一个仅 `0.125` margin（`20.0` vs `19.875`）的近 tie（同机官方 vLLM 0.28.0 DSpark 在自然提示下同样为 `exact_match_to_wide_greedy: False`）。

## 3. 端到端性能对比（8 × RTX 5090，8,192 KV blocks）

所有服务均使用同一客户端与负载（`--blocks 8192 --prefill-token-budget 2048 --freeze-gc --c4-aux-streams --shared-max-rows 128 --c4-max-rows 128 --ep-gather-max-rows 32`），计时均为客户端 SSE 端到端墙钟。

### 单请求与自然提示（每副本 batch = 1）

- **004 单请求**：归档 seed42 拼接输入，截取 `128 / 512 / 4096`，每条固定生成 256 token，各重复 3 次取中位数（全部 9/9 条逐 token 与关闭组完全一致）。
- **自然提示**：官方 `thinking` 模板下的中文系统解释、Python 编程、概率推导三题，每条固定生成 128 token，重复 3 次取中位数。

| 负载 | 关闭 DSpark | 优化前 DSpark (`K=3`) | **优化后 v2 (`K=3`)** | **优化后 v2 (`K=4`)** | 相对关闭加速比 |
|---|---:|---:|---:|---:|---:|
| 单请求 ctx=128 | 92.27 tok/s | 165.44 tok/s | **291.11 tok/s** | **316.93 tok/s** | **3.15× (`K=3`) / 3.43× (`K=4`)** |
| 单请求 ctx=512 | 91.65 tok/s | 165.72 tok/s | **289.75 tok/s** | **315.76 tok/s** | **3.16× (`K=3`) / 3.45× (`K=4`)** |
| 单请求 ctx=4096 | 91.00 tok/s | 162.85 tok/s | **284.73 tok/s** | **312.04 tok/s** | **3.13× (`K=3`) / 3.43× (`K=4`)** |
| 单请求 TTFT (128 / 512 / 4096) | 92.9 / 108.2 / 691.9 ms | 103.8 / 114.2 / 708.4 ms | **84.9 / 106.6 / 690.8 ms** | **84.8 / 107.0 / 691.7 ms** | 持平或略优 |
| 自然提示：系统（接受率 `K=3` 71.6%） | 91.66 tok/s | 126.06 tok/s | **229.03 tok/s** | 205.03 tok/s | **2.50× (`K=3`)** |
| 自然提示：代码（接受率 `K=3` 65.0%） | 91.17 tok/s | 114.03 tok/s | **222.37 tok/s** | 203.44 tok/s | **2.44× (`K=3`)** |
| 自然提示：数学（接受率 `K=3` 64.2%） | 91.26 tok/s | 119.86 tok/s | **218.29 tok/s** | 215.92 tok/s | **2.39× (`K=3`)** |

单请求 `K=3` 步耗时拆解：优化前 `step = 20.41 ms`（`verify = 15.17 ms`、`proposal = 2.16 ms`、其余宿主/同步开销 `3.09 ms`）；优化后 **`step = 11.96 ms`**（`verify = 11.16 ms`、`proposal = 1.72 ms` 异步重叠、非 verify 暴露开销压缩至 **`0.80 ms`**）。

> **`K=3` vs `K=4` 权衡**：在 `TP4×DP2` 下，`K=3`（4 个验证行）恰好整除 `TP=4` 无 SP 填充（`verify = 11.16 ms`），因此在自然提示与大 batch (`b16`) 上显著快于 `K=4`（5 个验证行触发 SP 填充 `5 → 8`，`verify` 增至 `13.13 ms`，且自然文本第 4 个候选接受率降至 ~50%）；仅在近 100% 接受率的重复续写与 `b4` 上 `K=4` 更优。因此保持 `--dspark-tokens 3` 为默认最优值。

### 中大并发（`b4` / `b16`）与 004 长测（256 并发）

- **`b4` / `b16`**：同时发出 `2B` 条请求（每副本 `B` 条，输入 512、输出 128），重复 3 次取整机端到端输出吞吐中位数；开启 `--dspark-max-batch 16`。
- **004 长测**：seed42 的 256 条变长并发请求（132,020 in / 1,036,617 out），`--dspark-max-batch 1` 触发高并发自动回退异步 decode。

| 负载 | 关闭 DSpark | 优化前 DSpark (`K=3`) | **优化后 v2 (`K=3`)** | **优化后 v2 (`K=4`)** | 相对关闭变化 |
|---|---:|---:|---:|---:|---|
| 每副本 `b4`（整机 8 并发） | 523.7 tok/s | 310.1 tok/s (-40.8%) | **657.5 tok/s** (接受 73.4%) | **705.5 tok/s** (接受 73.0%) | **+25.5% (`K=3`) / +34.7% (`K=4`)** |
| 每副本 `b16`（整机 32 并发） | 1,068.6 tok/s | 603.6 tok/s (-43.5%) | **1,403.3 tok/s** (接受 81.5%) | 1,346.5 tok/s (接受 74.9%) | **+31.3% (`K=3`) / +26.0% (`K=4`)** |
| 004 长测（256 并发） | 3,941.3 tok/s (TTFT 5.55s, TPOT 40.04ms) | 3,931.1 tok/s | **3,936.0 tok/s** (TTFT 5.56s, TPOT 40.13ms, 256/256 一致, 0 抢占) | — | **-0.13%（自动回退异步，8,163 重叠步）** |

> **为什么 256 并发不开启 DSpark**：每副本 128 并发时 FP8 注意力投影、LM head 与 Marlin MoE 已进入 Compute-Bound 区间，强行将目标验证批宽放大 `4×`（`128 → 512`）会把被拒候选变成纯算力浪费并破坏异步调度重叠；同机 vLLM 0.28.0 实测也在 `c=8` 时即出现 DSpark 吞吐低于常规 decode（`276.6` vs `658.4 tok/s`）。因此生产口径下采用低并发投机、高并发自动回退常规异步 decode 的混合策略。

## 4. 显存与自动定容

- **增量显存**：启用 DSpark 后单卡常驻新增约 **1.57 GiB**（含 `48.4 MiB` 草稿滑动窗口 KV），runner 侧新增 `48.0 MiB` 目标特征缓冲；8,192 页下服务期单卡峰值 `allocated` 从 `26.63 GiB` 升至 `28.27 GiB`。
- **自动定容**（`utilization=0.94`，`prefill_token_budget=2048`，`c4_aux_streams=True`）：
  - 关闭 DSpark：自动定容 **`8,508` 页**；
  - 开启 DSpark（`K=3, max_batch=1`）：自动定容 **`1,412` 页**（此前未 `empty_cache()` 时在 161-page probe 阶段直接报错）。

## 5. 复现命令与证据目录

原始日志、逐请求完整输出、rank 统计与定容 JSON 保留在：
- `/data/syh/infra/stage1/dspark-opt-v2`（最终 v2 全量单请求、自然提示、`b4`/`b16`、004 长测与 `check_dspark` 验收）
- `/data/syh/infra/stage1/dspark-opt-check`（`K=3`/`K=4` 官方参考校验与自动定容验证）
- `/data/syh/infra/stage1/dspark-0731-A0vX6S`（基线 `serve-off-clean` 与优化前对照记录）

```bash
cd /data/syh/infra/vllm-from-scratch
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
export MINIVLLM_COMPRESS_BACKEND=triton MINIVLLM_MHC_BACKEND=triton
M=/data/syh/models/DeepSeek-V4-Flash-0731
B=benchmarks/dsv4_block

# 1. CPU 单元测试
python -m pytest tests/dsv4/test_dspark.py

# 2. 8 卡正确性与官方草稿对齐
python -m torch.distributed.run --standalone --nproc_per_node=8 "$B/isolated.py" \
  "$B/check_dspark.py" "$M" /data/syh/infra/stage1/tp8-vllm-speed-sweep/seed42-256.json \
  /tmp/dspark-check --dspark --dspark-verifier block --tokens 3 \
  --reference /data/syh/infra/stage1/dspark-0731-A0vX6S/base
python "$B/check_dspark_reference.py" "$M" /tmp/dspark-check/official-reference

# 3. 8 卡服务启动（低并发 DSpark + 高并发自动回退异步 decode）
python -m torch.distributed.run --standalone --nproc_per_node=8 "$B/isolated.py" \
  "$B/perf_server.py" "$M" /tmp/dspark-serve \
  --blocks 8192 --prefill-token-budget 2048 --freeze-gc --c4-aux-streams \
  --shared-max-rows 128 --c4-max-rows 128 --ep-gather-max-rows 32 \
  --dspark --dspark-verifier block --dspark-tokens 3 --dspark-max-batch 1 --port 38441
```
