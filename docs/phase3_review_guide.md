# Phase 3 Code Review Guide — `v1/spec_decode/`, `v1/engine/`, & `entrypoints/openai/`

Phase 3 completes the full vLLM V1 serving stack on top of Phase 1 (`model_executor/`) and Phase 2 (`v1/core/`, `v1/worker/gpu/`, `v1/sample/`), strictly isolated from upstream `vllm`.

---

## 1. Module-by-Module Mapping to `vllm 0.28.0`

| `dsv4_vllm` File | vLLM 0.28.0 Counterpart | Key Responsibilities & Review Points |
|---|---|---|
| [dspark_model.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/spec_decode/dspark_model.py) | `vllm/v1/spec_decode/eagle.py` + `mtp_proposer.py` | 3-stage checkpoint-backed DSpark draft model (`mtp.0..2`), reusing Phase 1 `HyperConnectionLayer`, `DeepseekV4MoE`, `FP8BlockLinear`, `ParallelLMHead`. Captures dual CUDA graphs: greedy `graphs` (always computes all `width=4` Markov steps so Phase 4 `adaptive_k` slices `[:, :k]` with zero extra graphs) and stochastic `logits_graphs`. |
| [dspark_proposer.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/spec_decode/dspark_proposer.py) | `vllm/v1/spec_decode/eagle.py::EagleProposer` | Verification & proposal lifecycle: `select_num_candidates(active)` (`adaptive_k`), deferred `block_tables.windows.retire(retire_spans)` strictly through the accepted prefix, lossless `RejectionSampler` verification for `temperature > 0` with TP4 broadcast, and non-blocking pinned-memory greedy proposal overlap. |
| [detokenizer.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/engine/detokenizer.py) | `vllm/v1/engine/detokenizer.py` | $O(1)$-per-step sliding-prefix `IncrementalDetokenizer` (UTF-8 / CJK / emoji safe, never emits `U+FFFD` mid-character) + `StopStringFilter` tail buffer. |
| [core.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/engine/core.py) | `vllm/v1/engine/core.py::EngineCore` | Owns `GPUWorker`, `KVCacheManager`, `AsyncScheduler`, optional `DSparkProposer`, `_WorkerGC` freeze, and `PendingAsyncDecode` 1-step CPU/GPU lookahead. Automatically switches out of DSpark back to `AsyncScheduler` when global replica load exceeds `max_batch_per_replica`. |
| [coordinator.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/engine/coordinator.py) | `vllm/v1/engine/coordinator.py` + `core.py::EngineCoreProc` | 8-GPU `torchrun` (TP4×DP2, EP8) ZMQ IPC server (`req.ipc` PULL / `res.ipc` PUSH), least-loaded DP2 replica routing, rank-4 → rank-0 P2P `send_object_list`/`recv_object_list`, atomic `ready.json`, clean signal teardown. |
| [async_llm.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/v1/engine/async_llm.py) | `vllm/v1/engine/async_llm.py` + `core_client.py` | Decoupled CPU `MPClient` + `AsyncLLM`: loads `tokenizer.json` + `encoding/encoding_dsv4.py`, validates sampling & length limits, and uses non-cancellable `abort_nowait()` in `finally:` blocks. |
| [protocol.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/entrypoints/openai/protocol.py) | `vllm/entrypoints/openai/protocol.py` | Pydantic OpenAI schemas (`CompletionRequest`, `ChatCompletionRequest`, `StreamOptions`) with `extra="ignore"` for full `vllm bench serve` compatibility. |
| [api_server.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/entrypoints/openai/api_server.py) | `vllm/entrypoints/openai/api_server.py` | Independent FastAPI + Uvicorn server (`/health`, `/v1/models`, `/tokenize`, `/v1/completions`, `/v1/chat/completions`, `/shutdown`). Emits the final `choices: [], usage: {...}` SSE chunk required by `vllm bench serve`. |
| [launcher.py](file:///data/syh/infra/vllm-from-scratch/dsv4_vllm/entrypoints/openai/launcher.py) | `vllm serve` CLI | Single command spawning isolated 8-GPU `coordinator.py` + isolated CPU `api_server.py` (`CUDA_VISIBLE_DEVICES=""`) under `benchmarks/isolated.py`. |

---

## 2. Key Architectural Highlights to Review

1. **Zero-Overhead Process Isolation (GIL-Free GPU Loop)**:
   `launcher.py` spawns the FastAPI/Uvicorn frontend in a CPU-only process (`CUDA_VISIBLE_DEVICES=""`) talking to rank 0 of the 8-GPU `DPCoordinator` over Unix-domain ZMQ IPC (`ipc://.../req.ipc` & `res.ipc`). HTTP JSON parsing, chat template rendering, and incremental detokenization never contend with GPU scheduling.
2. **Dynamic DSpark Burst Fallback**:
   In `EngineCore.step()`, when active requests per replica exceed `SpeculativeConfig.max_batch_per_replica` (default 16), `EngineCore` drains any pending state, disables `runner.draft_hook` and `runner.defer_retirement`, and seamlessly falls back to `AsyncScheduler` (1-step overlapped decode) — preventing high-concurrency DSpark regressions like the 256-concurrency saturation observed earlier.
3. **Zero-Extra-Graph Adaptive $K$**:
   In `DSparkDraftModel._propose_all_width()`, Markov head step $j$ depends only on `local_logits[:, j]` and `token_{j-1}`, independent of the target depth $K$. Capturing all `width=4` steps inside one CUDA Graph lets `propose(..., num_candidates=k)` slice `[:, :k]` dynamically at runtime without capturing separate graphs per $K$.

---

## 3. Verification Commands

```bash
# 1. Phase 3 unit + real GPU 3-layer EngineCore + OpenAI/ZMQ integration (zero vllm imports)
PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 \
  python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py

# 2. Launch full 8-GPU OpenAI server (when all 8 GPUs are idle)
python3 -m dsv4_vllm.entrypoints.openai.launcher /data/syh/models/DeepSeek-V4-Flash-0731 \
  --port 8000 --served-model-name dsv4 --dspark --adaptive-k
```
