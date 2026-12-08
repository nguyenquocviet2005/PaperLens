#!/usr/bin/env bash
# Phase 2 (all local, no paid APIs): run sequentially so the 8 GB GPU is never shared.
set -u
cd "$(dirname "$0")/../.."
PY=../../.venv.bench/bin/python
LOG=evaluation/results/chunking_bench/logs
export HF_HUB_OFFLINE=1
filt='^(data|[a-z_0-9+]+ +[a-z_0-9:.\-]+ +units)|Error|Traceback'

# 2a: embedders, late chunking, ColBERT, reranking on the structure-aware chunkers
$PY -m evaluation.chunking_bench.run --split test \
  --chunkers paragraph,section256,section450,prod_children,recursive256,sentwin2 \
  --retrievers dense:bge-small-inst,dense:bge-base-inst,dense:qwen3-0.6b,dense:late-naive,dense:late \
  2>&1 | grep -E "$filt" > $LOG/phase2a_embed.log
$PY -m evaluation.chunking_bench.run --split test \
  --chunkers paragraph,section450,prod_children \
  --retrievers colbert,rerank:hybrid_norm:bge-small,rerank:dense:bge-small \
  2>&1 | grep -E "$filt" > $LOG/phase2b_colbert_rerank.log
$PY -m evaluation.chunking_bench.run --split test \
  --chunkers prod_s2b --retrievers rerank_ret:hybrid:bge-small,rerank_ret:hybrid_norm:bge-small \
  2>&1 | grep -E "$filt" > $LOG/phase2c_s2b_rerank.log

# 2d: contextual retrieval with a local 1.5B model on a 100-paper subset
$PY -m evaluation.chunking_bench.contextual --split test --chunker section450 --limit 100 \
  > $LOG/phase2d_contexts.log 2>&1
$PY -m evaluation.chunking_bench.run --split test --limit 100 --tag _sub100 \
  --chunkers section450,section450+hdr,section450+ctx \
  --retrievers bm25_norm,dense:bge-small,hybrid_norm:bge-small \
  2>&1 | grep -E "$filt" > $LOG/phase2e_contextual_eval.log
echo done > $LOG/phase2.done
