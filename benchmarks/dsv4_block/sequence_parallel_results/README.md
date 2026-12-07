# DeepSeek-V4-Flash-0731｜Triton mHC + Sequence Parallel 八卡对照

## 使用方式

八卡完整模型默认开启 Sequence Parallel，并使用 Triton mHC。启动生成或压测服务时加 `--no-sequence-parallel` 可关闭。显式传入 `--sequence-parallel` 可开启。复跑未显式传参的旧脚本时，可以设置 `MINIVLLM_SEQUENCE_PARALLEL=0`。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
    --module minivllm.generate_dsv4 /data/syh/models/DeepSeek-V4-Flash-0731 \
    --prompt 'The capital of France is' --no-sequence-parallel
```

## 测试配置

2026-12-07，NSSL-5090X8，8×RTX 5090，TP4 × DP2、EP8、Marlin。两组显式使用 Triton mHC，Sequence Parallel 先关后开。每组固定 10,600 个 64-token KV 页、128 个请求槽/副本和 19 个 CUDA Graph 档位。端到端每副本每步调度预算为 256 tokens，两个开关组的输入哈希、KV 布局、捕获档位和输出 token 配额一致。

## 端到端

[端到端逐轮数据](end-to-end-rounds.csv)。短测每组预热一轮，测三轮后对每个指标取中位数。每轮 256 并发请求，每条输入 128、输出 256 token。长测每组一轮，使用 004 的 seed42 请求集，256 条请求合计 132,020 个输入、1,036,617 个输出 token。两组均完成全部请求，客户端错误为零。TTFT 从发出请求到首 token，TPOT 按每请求首末 token 之间的时间除以后续 token 数。

| 负载 | 指标 | SP 关闭 | SP 开启 | 开启变化 |
|---|---|---:|---:|---:|
| 短测 | 输出 tok/s | 2,650.6 | 3,007.2 | +13.5% |
| 短测 | 平均 TTFT (s) | 4.425 | 4.219 | -4.7% |
| 短测 | p95 TTFT (s) | 8.931 | 8.661 | -3.0% |
| 短测 | 平均 TPOT (ms) | 72.01 | 61.77 | -14.2% |
| 短测 | p95 TPOT (ms) | 79.39 | 70.25 | -11.5% |
| 短测 | 总墙钟 (s) | 24.73 | 21.79 | -11.9% |
| 长测 | 输出 tok/s | 2,287.7 | 2,673.0 | +16.8% |
| 长测 | 平均 TTFT (s) | 16.940 | 16.283 | -3.9% |
| 长测 | p95 TTFT (s) | 36.460 | 35.123 | -3.7% |
| 长测 | 平均 TPOT (ms) | 67.65 | 57.83 | -14.5% |
| 长测 | p95 TPOT (ms) | 90.33 | 82.17 | -9.0% |
| 长测 | 总墙钟 (s) | 453.13 | 387.80 | -14.4% |

| 组别 | 设备显存峰值 (GiB/卡) | 长测最少剩余 KV 页 | 长测抢占数 | 长测 DP0 graph step p50 (ms) | 长测 DP0 prefill/mixed step p50 (ms) |
|---|---:|---:|---:|---:|---:|
| 关 | 27.40 | 5,523 | 0 | 48.08 | 106.51 |
| 开 | 28.11 | 5,523 | 0 | 40.42 | 100.98 |

| 轮次 | SP 关 tok/s | SP 开 tok/s | 首 token 一致 | 前 16 token 一致 |
|---|---:|---:|---:|---:|
| short1 | 2,645.5 | 3,007.2 | 256/256 | 256/256 |
| short2 | 2,673.4 | 3,035.2 | 256/256 | 256/256 |
| short3 | 2,650.6 | 2,956.7 | 256/256 | 256/256 |
| long | 2,287.7 | 2,673.0 | 254/256 | 221/256 |

## 任务得分

[逐题得分](task-scores.csv)。使用上次 mHC 对照的同一份题目、输入 token 和官方非 thinking chat 模板。ARC-Challenge 为官方测试集中全部 1,165 道四选一题，在同一前缀下计算四个候选 logits。GSM8K 按种子 20261206 固定抽取 256 道题，零样本 greedy，输出上限 1,024 token。主判分使用 `####` 行的精确数值。置信区间为配对 bootstrap。

| 任务 | SP 关闭 | SP 开启 | 差值 (百分点) | 关对开错 / 关错开对 | 差值 95% 区间 (百分点) |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 1119/1165 (96.05%) | 1119/1165 (96.05%) | +0.00 | 1 / 1 | -0.26 至 +0.26 |
| GSM8K 严格数值 | 249/256 (97.27%) | 251/256 (98.05%) | +0.78 | 1 / 3 | -0.78 至 +2.34 |
| GSM8K 显式答案 | 249/256 (97.27%) | 251/256 (98.05%) | +0.78 | 1 / 3 | -0.78 至 +2.34 |

ARC 选项一致 1163/1,165 题。GSM8K 完整输出 token 一致 40/256 题，触及输出上限为关闭 1、开启 0 题。

## 八卡回归

八卡 SP 开关两组均通过 003，包括 12 步参考 greedy、19 个 capture 档位、3→4 与 127→128 padding、空副本和服务调度。每组内 eager/graph 的 logits 和有效 KV 抽样逐位一致。513 选 512 的合成前缀在位置 2051 的 DP0/DP1 首选 token 为 SP 关闭时 407/828，开启时 828/828。关闭组的分歧符合现有 003 回归的特定例外。CPU 测试 12 项通过。

切换默认值后，不传开关和显式传入 `--no-sequence-parallel` 各重跑了一次八卡 003，两组均通过。

## 证据

测试代码为 `df5ecd17e7efee39ace85ca1c818b2a802401301`。服务器目录为 `/data/syh/infra/stage1/dsv4-mhc-sp-qzkc9x`。原始报告包的 [SHA-256](archives.sha256) 随本页保存，包内包含压测逐轮结果、调度与 GPU 采样、逐题输出、固定题目、环境版本和复跑脚本。

任务题库 SHA-256 为 `64f371754fa5699f541dadc1c4c0d7045f7d23dbea87a3be4b4b36353ded2275`。

从服务器的仓库根目录执行以下命令，可在独立目录重跑两组。两组依次等待八卡空闲。

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
A=/data/syh/infra/stage1/dsv4-mhc-sp-qzkc9x
R=$(mktemp -d /data/syh/infra/stage1/dsv4-mhc-sp-replay-XXXXXX)
ln -s "$PWD" "$R/source"
unzip -q "$A/dsv4-triton-mhc-sp.zip" bench.sh summarize.py \
    task-quality/launch.sh task-quality/bootstrap.py task-quality/task_eval.py \
    task-quality/fixture.json task-quality/quality.ready task-quality/score.py -d "$R"
MINIVLLM_SEQUENCE_PARALLEL=0 bash "$R/bench.sh"
python "$R/summarize.py" > "$R/summary.json"
bash "$R/task-quality/launch.sh"
python "$R/task-quality/score.py" > "$R/task-quality/quality-summary.json"
```
