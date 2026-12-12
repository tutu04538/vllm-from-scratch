# 八卡 RTX 5090 上的 DeepSeek-V4-Flash-0731 推理引擎

本分支为精简独立的 DeepSeek-V4-Flash-0731 八卡推理栈，直接从官方 FP8/MXFP4 safetensors 加载 43 个 decoder 层及 3 层 DSpark 草稿头，不依赖上游 `vllm` 运行时（启动器通过 `benchmarks/dsv4_block/isolated.py` 强制隔离验证）。

部署拓扑固定为单机 8×RTX 5090（SM120）：每 4 卡运行一个 TP4 副本（DP2），8 卡共同承载 256 个 MXFP4 路由专家（EP8），支持：
- **连续批处理与纯 Decode 异步调度**：分块 Prefill、独立逻辑/物理页池（SWA + C4 + C128 压缩 KV）、`AsyncScheduler` 重叠与静态 CUDA Graph 桶。
- **DSpark 投机解码**：`TP4×DP2` Block/Serial 验证、草稿异步提案重叠、高并发自动零开销回退常规异步 Decode。
- **非零温度采样与无损拒绝采样**：支持 `temperature`、`top_k`、`top_p`、`min_p`、`seed`（贪心路径保持零额外开销，FlashInfer SM120 采样 + Leviathan et al. 无损拒绝采样）。
- **独立进程 OpenAI FastAPI + Uvicorn + ZMQ IPC 服务前端**：与 8 卡 GPU 后端彻底解耦 GIL，支持 `/health`、`/v1/models`、`/tokenize`、`/v1/completions`、`/v1/chat/completions`（含 DeepSeek-V4 对话模板、UTF-8 增量 detokenizer、SSE `include_usage` 契约，可直接对接 `vllm bench serve`）。

## 从一条请求读代码

1. **入口与服务前端**：
   - 命令行生成：[generate_dsv4.py](minivllm/generate_dsv4.py)
   - 独立 OpenAI FastAPI + ZMQ IPC 前端与 8 卡后端：[serve_dsv4.py](minivllm/entrypoints/serve_dsv4.py)、[dsv4_openai_frontend.py](minivllm/entrypoints/dsv4_openai_frontend.py)、[dsv4_zmq_backend.py](minivllm/entrypoints/dsv4_zmq_backend.py)
2. **调度、引擎与投机验证**：
   - [engine/deepseek_v4.py](minivllm/engine/deepseek_v4.py)、[engine/scheduler.py](minivllm/engine/scheduler.py)、[engine/dspark.py](minivllm/engine/dspark.py)
3. **Runner、CUDA Graph 与采样**：
   - [worker/gpu/dsv4_runner.py](minivllm/worker/gpu/dsv4_runner.py)、[worker/gpu/dsv4_cache_tables.py](minivllm/worker/gpu/dsv4_cache_tables.py)、[worker/gpu/dsv4_memory.py](minivllm/worker/gpu/dsv4_memory.py)、[models/deepseek_v4/sampler.py](minivllm/models/deepseek_v4/sampler.py)
4. **模型与算子**：
   - 完整模型与 DSpark：[models/deepseek_v4/model.py](minivllm/models/deepseek_v4/model.py)、[models/deepseek_v4/dspark.py](minivllm/models/deepseek_v4/dspark.py)
   - 单层与核心算子：[block.py](minivllm/models/deepseek_v4/block.py)、[paged.py](minivllm/models/deepseek_v4/paged.py)、[compress_main_triton.py](minivllm/models/deepseek_v4/kernels/compress_main_triton.py)、[mhc_triton.py](minivllm/models/deepseek_v4/kernels/mhc_triton.py)、[experts.py](minivllm/models/deepseek_v4/kernels/experts.py)、[parallel.py](minivllm/models/deepseek_v4/parallel.py)

## 本机环境与依赖

NSSL-5090X8 验收环境：Python 3.10.12、PyTorch 2.13.0（CUDA 13.0）、Triton 3.7.1、FlashInfer 0.6.18、DeepGEMM 2.6.1、safetensors 0.8.0、tokenizers 0.22.2、fastapi 0.136.3、uvicorn 0.54.0、pyzmq 27.3.0。首次运行会使用 Ninja 编译 [minivllm/csrc/dsv4](minivllm/csrc/dsv4) 内的 Marlin MXFP4 / 路由 / 量化 / 激活等原生 CUDA 算子（来源见 [PROVENANCE.md](minivllm/csrc/dsv4/PROVENANCE.md)）。

## 快速启动

### 1. 命令行生成（支持非零温度与 DSpark）

```bash
cd /data/syh/infra/vllm-from-scratch
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
MODEL=/data/syh/models/DeepSeek-V4-Flash-0731

python -m torch.distributed.run --standalone --nproc-per-node=8 --module minivllm.generate_dsv4 "$MODEL" \
  --prompt '简要解释张量并行。' --max-tokens 64 --temperature 0.6 --top-p 0.95 --seed 42 --dspark
```

### 2. 启动 OpenAI 兼容服务（独立 FastAPI + ZMQ IPC）

```bash
python -m minivllm.entrypoints.serve_dsv4 "$MODEL" \
  --host 127.0.0.1 --port 8000 --served-model-name dsv4 \
  --ep-reduce-dtype bf16 --tp-reduce-dtype bf16 --gpu-memory-utilization 0.94
# 如需启用 DSpark：追加 --dspark --dspark-verifier block --dspark-tokens 3 --dspark-max-batch 16
```

启动后可直接使用标准 OpenAI SDK 或 `python -m vllm.entrypoints.cli.main bench serve` 压测（配对压测脚本见 [run_openai_bench.py](benchmarks/dsv4_block/run_openai_bench.py)）。

## 单元测试与基准报告

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python -m pytest -v tests/dsv4
```

历史验收与性能对比报告保留在 `benchmarks/dsv4_block/`：
- [001–005 验收总索引](benchmarks/dsv4_block/README.md)（含 [004 同机吞吐对照](benchmarks/dsv4_block/004.md)、[005 显存自动定容](benchmarks/dsv4_block/005.md)）
- [长测吞吐逐项优化记录](benchmarks/dsv4_block/long_perf_results/README.md) & [纯 Decode 异步调度](benchmarks/dsv4_block/long_perf_results/async_decode.md)
- [八卡 DSpark 投机解码验收报告](benchmarks/dsv4_block/dspark_report.md)
- [精简栈与原 Triton 分支对照](benchmarks/dsv4_block/phase1-slim.md)
