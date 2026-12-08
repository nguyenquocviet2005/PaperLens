#!/usr/bin/env bash
# Runs evaluation/inference_load.py against a private Ollama server (port 11435) in
# three serving configurations. The system Ollama service is left untouched.
set -u
cd "$(dirname "$0")/.."
OUT=evaluation/results/inference_load
mkdir -p "$OUT"
export OLLAMA_MODELS=/home/ollama-models/models OLLAMA_HOST=127.0.0.1:11435 OLLAMA_KEEP_ALIVE=30m

run() {  # label, then env assignments for the server
  local label=$1; shift
  env "$@" /usr/local/bin/ollama serve > "$OUT/server_$label.log" 2>&1 &
  local pid=$!
  until curl -s http://127.0.0.1:11435/api/version >/dev/null; do sleep 1; done
  ( sleep 90; { date; OLLAMA_HOST=127.0.0.1:11435 ollama ps; nvidia-smi --query-gpu=memory.used --format=csv; } > "$OUT/ps_$label.txt" ) &
  python3 -m evaluation.inference_load --url http://127.0.0.1:11435 --label "$label" --levels 1,2,4,8
  kill "$pid"; wait "$pid" 2>/dev/null
  sleep 3
}

run p1      OLLAMA_NUM_PARALLEL=1
run p4      OLLAMA_NUM_PARALLEL=4
run p4_q8kv OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0
echo ALL_DONE
