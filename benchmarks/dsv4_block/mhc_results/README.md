# DeepSeek V4 mHC 后端

单层和完整模型都默认使用 Triton mHC。选择在 Python 进程启动时生效。加载模型前设置下列变量可复用 TileLang 实现。

```bash
export MINIVLLM_MHC_BACKEND=tilelang
```

## 八卡对照

本页对照使用关闭的 Sequence Parallel。八卡默认配置和单独切换 Sequence Parallel 的结果见 [Sequence Parallel](../sequence_parallel_results/README.md)。

三组对照使用同一份 DeepSeek-V4-Flash-0731 权重和软件快照。代码快照基于 `6eac2e5` 加这次的 mHC 实现，当时通过环境变量显式选择两个后端。本次提交将已测的 Triton 路径设为默认。

| 验证 | 结果 | 明细 |
|---|---|---|
| 端到端 | 短测吞吐 +3.0%，长测 +0.6%。平均 TTFT 分别下降 7.1% 和 4.8%。 | [报告](end-to-end.md) · [逐轮数据](end-to-end-rounds.csv) |
| 固定 token 历史 | 33 个目标位置中 16 个 top-1 翻转，其中 6 个超过两个 BF16 ULP。恢复原并发续写后复现全部 33 个原始翻转。 | [报告](logits-regression.md) · [固定历史](logits-fixed-history.csv) · [原并发历史](logits-original-context.csv) |
| 任务得分 | ARC-Challenge 为 1,118/1,165 → 1,119/1,165，GSM8K 为 248/256 → 249/256。 | [报告](task-quality.md) · [逐题得分](task-scores.csv) |

任务得分结论覆盖本轮的科学选择题与数学样本。固定历史测试仍记录到逐 token 与 logits 差异。旧版 001–005 报告的参考条件可用 TileLang 回退复跑。

## 003 回归

八卡默认 Triton 与 TileLang 回退均验证了 12 步参考 greedy、各档 CUDA Graph 的 eager/graph 一致性、有效 KV 和服务请求生命周期。

Triton 在 513 选 512 的合成测试中，DP0 和 DP1 于位置 2051 分别选中 `407` 和 `828`，两个候选在每个副本中的分差都是 0.125。003 的跨副本断言仅对这个已记录的位置、token 对和分差有专门检查，其余位置和 TileLang 继续要求 greedy 一致。每个副本内部的 eager/graph logits 与抽样 KV 保持逐位一致。

## 复跑

结果表和逐题数据随提交保存。服务器原始包包含全词表 logits、生成记录、固定输入和当时的测试脚本。归档根目录为 `/data/syh/infra/stage1/dsv4-mhc-e2e-x2IIcI`，相对路径和校验值见 [archives.sha256](archives.sha256)。

在 NSSL-5090X8 上从仓库根目录执行下列命令。每条命令使用独立的新输出目录，等待八卡可用后启动。任务分数脚本使用官方模型自带 tokenizer。

```bash
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
A=/data/syh/infra/stage1/dsv4-mhc-e2e-x2IIcI
B=benchmarks/dsv4_block/mhc_results/reproduce.py
python "$B" e2e "$A/mhc-e2e.zip" /data/syh/infra/stage1/mhc-e2e-replay
python "$B" logits "$A/logits-regression/mhc-logits-regression.zip" /data/syh/infra/stage1/mhc-logits-replay
python "$B" quality "$A/task-quality/mhc-task-quality.zip" /data/syh/infra/stage1/mhc-quality-replay
```
