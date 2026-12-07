# Triton mHC｜代表性任务得分对照

在 NSSL-5090X8 的 8×RTX 5090 上复用前两轮测试的 DeepSeek-V4-Flash-0731 软件快照、权重和 TP4 × DP2、EP8、Marlin 配置，只切换 `MINIVLLM_MHC_BACKEND`。使用权重目录里的官方 DeepSeek-V4 chat 编码，关闭 thinking，逐题配对。两个后端依次跑同一份固定题目与输入 token。

ARC-Challenge 使用官方测试集全部 1,165 道四选一题，另有 7 道不同选项数量的题目。每题在同一 `Answer:` 前缀下比较四个单 token 选项的 logits。GSM8K 从官方测试集 1,319 题固定随机抽取 256 题，零样本 greedy，最多 1,024 个输出 token，按 `####` 行的数值精确判分。补充口径接受显式 final answer 或 boxed 数值。

| 任务 | TileLang | Triton | Δ 百分点 | TileLang 正确、Triton 错误 | Triton 正确、TileLang 错误 |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 1118/1165（95.97%） | 1119/1165（96.05%） | +0.09 | 2 | 3 |
| GSM8K 严格数值 | 248/256（96.88%） | 249/256（97.27%） | +0.39 | 2 | 3 |
| GSM8K 显式答案 | 248/256（96.88%） | 249/256（97.27%） | +0.39 | 2 | 3 |

两后端选中相同 ARC 选项的题目为 1160/1165。GSM8K 的完整输出 token 序列一致 38/256。两组达到 GSM8K 输出上限的题数为 TileLang 0、Triton 1。

ARC-Challenge 的配对 bootstrap 95% 区间 -0.26 到 +0.43 个百分点，精确双侧 McNemar p=1.000。

GSM8K 的配对 bootstrap 95% 区间 -1.17 到 +1.95 个百分点，精确双侧 McNemar p=1.000。

### 数据与复跑

- 随机种子为 20261206。
- `arc-challenge-test.jsonl` SHA-256 为 `df798a60903a9f25d0b0dfe7e83087230c3dcab539a351793b3462f4de2fa2e3`。
- `gsm8k-test.jsonl` SHA-256 为 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`。
- 服务器目录为 `/data/syh/infra/stage1/dsv4-mhc-e2e-x2IIcI/task-quality`。两份原始数据、固定题目、逐题分数、生成输出和复跑脚本都已归档。
- ARC 原始数据从 AI2 官方 ZIP 通过 HTTP Range 提取单个测试文件。
