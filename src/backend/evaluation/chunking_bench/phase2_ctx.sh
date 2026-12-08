#!/usr/bin/env bash
# Re-run of Phase 2d/2e after the batch-6 OOM. Context generation resumes from the cache.
set -u
cd "$(dirname "$0")/../.."
PY=../../.venv.bench/bin/python
LOG=evaluation/results/chunking_bench/logs
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
filt='^(data|[a-z_0-9+]+ +[a-z_0-9:.\-]+ +units)|Error|Traceback'
rm -f $LOG/phase2_ctx.done
$PY -m evaluation.chunking_bench.contextual --split test --chunker section450 --limit 100 --batch 2 \
  > $LOG/phase2d_contexts_retry.log 2>&1
$PY -m evaluation.chunking_bench.run --split test --limit 100 --tag _sub100 \
  --chunkers section450,section450+hdr,section450+ctx \
  --retrievers bm25_norm,dense:bge-small,hybrid_norm:bge-small \
  2>&1 | grep -E "$filt" > $LOG/phase2e_contextual_eval.log
echo done > $LOG/phase2_ctx.done
