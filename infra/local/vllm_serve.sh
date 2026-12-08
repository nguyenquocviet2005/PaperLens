#!/usr/bin/env bash
# Start the LLM server: Qwen3-8B (AWQ 4-bit) on vLLM, OpenAI-compatible API on 127.0.0.1:8001,
# Prometheus metrics on /metrics. Creates .venv.vllm on first run (several GB).
#
# Sized for an 8 GB GPU (RTX 4060 Laptop), measured in
# src/backend/evaluation/results/inference_load/README.md:
#   weights 5.7 GiB; the KV cache is set explicitly (1 GB, fp8 -> ~13.5k tokens) because
#   vLLM's profiler reserves ~1.2 GiB of activations and leaves too little otherwise;
#   prefill in 512-token chunks and CUDA graphs only for batch 1/2/4 keep activations small.
#   12,288-token context, as the Ollama setup had (4k evidence + 3k history + tools).
# Qwen3 thinking is disabled server-side; JSON-schema decoding (xgrammar) forbids free
# whitespace, which otherwise lets a constrained answer loop until max_tokens; generation is
# capped at 2,048 tokens by default (answers median ~125).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$ROOT/.venv.vllm"
RUN="$ROOT/runtime/local_infra"
PORT="${VLLM_PORT:-8001}"
mkdir -p "$RUN"

if [[ ! -x "$VENV/bin/vllm" ]]; then
  uv venv -q --python 3.12 "$VENV"
  # nvcc from pip: the fp8 KV cache uses FlashInfer, which compiles its kernels on first use.
  VIRTUAL_ENV="$VENV" uv pip install "vllm==0.35.0" "nvidia-cuda-nvcc==13.0.*" \
    "nvidia-cuda-runtime==13.0.*" "nvidia-cuda-cccl==13.0.*"
fi
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
[[ -e "$CUDA_HOME/lib64" ]] || ln -s lib "$CUDA_HOME/lib64"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"

if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "vLLM already running on :$PORT"; exit 0
fi
setsid nohup "$VENV/bin/vllm" serve Qwen/Qwen3-8B-AWQ \
  --served-model-name qwen3-8b-awq --host 127.0.0.1 --port "$PORT" \
  --max-model-len 12288 --kv-cache-memory 1000000000 --kv-cache-dtype fp8 \
  --max-num-seqs 4 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4]}' \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  --override-generation-config '{"max_new_tokens": 2048}' \
  > "$RUN/vllm.log" 2>&1 &
echo $! > "$RUN/vllm.pid"
echo -n "waiting for vLLM (first start compiles kernels, ~1-2 min)"
for _ in $(seq 1 120); do
  curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo " ready"; exit 0; }
  kill -0 "$(cat "$RUN/vllm.pid")" 2>/dev/null || { echo; tail -20 "$RUN/vllm.log"; exit 1; }
  echo -n "."; sleep 3
done
echo " timed out; see $RUN/vllm.log"; exit 1
