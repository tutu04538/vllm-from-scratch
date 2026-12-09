#!/usr/bin/env bash
# Run only when all eight GPUs are free. Strict token comparison gates timing.
set -euo pipefail
cd /data/syh/infra/vllm-from-scratch
source /data/syh/infra/stage1/tp8-sm120-8heads-fi0618/activate.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=12.0 PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
B=benchmarks/dsv4_block
W=/data/syh/infra/stage1/tp8-vllm-speed-sweep
M=/data/syh/models/DeepSeek-V4-Flash-0731
R=${1:?provide a new output directory}
mkdir -p "$R"
check_free() {
  if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
    echo 'GPUs are occupied; stopping before starting an eight-GPU run.' >&2
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader >&2
    exit 2
  fi
}
check_free
for backend in cute triton; do
  echo "Checking $backend $(date -Is)"
  MINIVLLM_COMPRESS_BACKEND=$backend python -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$B/isolated.py" "$B/check_single_decode.py" "$M" "$W/seed42-256.json" "$R/correct-$backend" \
    > "$R/correct-$backend.log" 2>&1
  check_free
done
python "$B/compare_compress_tokens.py" "$R/correct-cute" "$R/correct-triton" | tee "$R/token-comparison.log"
pid=
cleanup() { if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi; }
trap cleanup EXIT
for arm in cute1 triton1 triton2 cute2; do
  check_free
  backend=${arm%[12]}
  out="$R/$arm"
  mkdir -p "$out"
  port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
  printf 'backend=%s port=%s\n' "$backend" "$port" > "$out/config.txt"
  echo "Starting $arm $(date -Is)"
  MINIVLLM_COMPRESS_BACKEND=$backend python -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$B/isolated.py" "$B/perf_server.py" "$M" "$out" --blocks 10600 --prefill-token-budget 2048 \
    --freeze-gc --c4-aux-streams --shared-max-rows 128 --c4-max-rows 128 \
    --ep-gather-max-rows 32 --port "$port" > "$out/server.log" 2>&1 &
  pid=$!
  ready=0
  for _ in $(seq 1 360); do
    if curl -fs --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; exit 1; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'Server startup timeout' >&2; exit 1; }
  python "$B/single_request_perf.py" "$W" "$out" --port "$port"
  python "$B/perf_client.py" "$W" "$out" --port "$port" --full-token-ids --runs warmup long > "$out/client.log" 2>&1
  wait "$pid"
  pid=
  touch "$out/complete"
done
python "$B/summarize_compress_ab.py" "$R" | tee "$R/summary.log"
