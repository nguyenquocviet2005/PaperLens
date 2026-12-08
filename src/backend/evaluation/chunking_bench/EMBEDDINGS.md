# Embedding model comparison (QASPER test, 2026-12-09)

Which embedding model should retrieval use, and is it worth what it costs on CPU?

The data is the QASPER test split: 1,309 questions over 416 papers. The metric is evidence
recall at a context budget: the share of the gold evidence found in the first N tokens
returned. Differences are paired against production as configured on 2026-12-09
(`prod_s2b`, hybrid BM25 + bge-small, weighted RRF 0.45/0.55), with 95% bootstrap CIs.
Raw per-question results are in `results/chunking_bench/test/`.

## Retrieval quality (recall@1024)

| Chunker | Mode | bge-small (33M) | bge-base (109M) | Qwen3-Embedding-0.6B (596M) |
|---|---|---|---|---|
| prod_s2b (production) | dense | 0.540 | 0.565 | **0.619** (+0.087 [+0.061, +0.113]) |
| prod_s2b (production) | hybrid | 0.532 (current) | 0.543 | 0.562 |
| paragraph | dense | 0.738 | 0.752 | **0.800** (+0.058 [+0.039, +0.077]) |
| paragraph | hybrid | 0.742 | 0.747 | 0.776 |
| section450 | dense | 0.690 | 0.720 | **0.785** (+0.071 [+0.051, +0.093]) |
| section450 | hybrid | 0.713 | 0.707 | 0.748 |

Differences in brackets are against the hybrid bge-small run of the same chunker.

### Findings

1. **Qwen3-Embedding-0.6B is the best retriever under every chunker**, at +6 to +9
   points of recall@1024. The 95% CIs exclude zero in all three cases.
2. **bge-base is barely better than bge-small** (+1 to +3 points; most CIs include
   zero). Tripling the parameters within the same model family buys little. Moving to a
   stronger model family helps much more.
3. **Hybrid with BM25 helps a weak embedder and hurts a strong one.** With bge-small,
   hybrid is equal or slightly better than dense (+2.3 points on section450). With Qwen3,
   hybrid loses 2.4 to 5.7 points, because the fixed 0.45/0.55 fusion lets weaker BM25
   rankings pull good dense rankings down. The fusion weights should be tuned per
   embedder, or dense used alone.
4. **Chunking matters more than the embedder.** With the same bge-small hybrid setup,
   going from the production small-to-big chunker to paragraph chunks moves recall@1024
   from 0.532 to 0.742, a gain of 21 points. The best embedder adds about 6 to 9 points
   on top of that. The two gains stack: paragraph chunks with dense Qwen3 reach 0.800.

## Cost on CPU (production embeds on CPU, the GPU is kept for the LLM)

The models ran in sentence-transformers fp32 PyTorch on 4 threads of a Ryzen laptop
CPU, over 256 real paragraph chunks. TEI's optimized runtime will be faster in absolute
terms. The ratios between models are what matter here.

| Model | Dim | Chunks/s | Index one paper (~49 chunks) | Query latency (median) | Vector size / chunk |
|---|---|---|---|---|---|
| bge-small | 384 | 21.2 | ~2.3 s | 12 ms | 1.5 KB |
| bge-base | 768 | 6.4 | ~7.7 s | 33 ms | 3.0 KB |
| Qwen3-Embedding-0.6B | 1024 | 3.0 | ~16 s | 90 ms | 4.0 KB |

On the GPU, encoding the whole test split took 48 s for bge-small, 136 s for bge-base
and 200 s for Qwen3-0.6B.

### Trade-off

- **Query time:** Qwen3 adds about 80 ms per question. That is small next to the 8 s LLM
  answer.
- **Indexing:** it adds about 14 s per paper. Docling parsing on CPU already takes tens of
  seconds per paper, so the extra time is visible but not dominant.
- **Storage:** vectors are 2.7× larger than bge-small's (4.0 KB vs 1.5 KB per chunk).
- **Fit for this app:** papers are indexed once and queried many times, so the extra
  recall is worth the cost here.

Recommended change:
- Use Qwen3-Embedding-0.6B, dense only or with re-tuned fusion weights.
- Use paragraph or section chunks.
- Re-run the answer-correctness evaluation after the change, to confirm that the
  retrieval gain carries through to answers.

## A larger model: Qwen3-Embedding-4B

The 4B model in fp16 (~8 GB) does not fit the 8 GB GPU, so it ran with int8 weights
(bitsandbytes). To separate the effect of int8 from the effect of model size, the 0.6B
model was also run in int8. It matched fp16 (paragraph 0.799 vs 0.800, section450
0.787 vs 0.785), so int8 itself costs nothing measurable here.

| Chunker | Mode | 0.6B (fp16) | 4B (int8) | 4B vs 0.6B, recall@1024 |
|---|---|---|---|---|
| paragraph | dense | 0.800 | **0.826** | +0.026 [+0.012, +0.041] |
| paragraph | hybrid | 0.776 | 0.783 | |
| section450 | dense | 0.785 | 0.795 | +0.010 [-0.005, +0.026] |
| section450 | hybrid | 0.748 | 0.759 | |

At recall@512 the gain is larger: 0.655 → 0.690 for paragraph and 0.608 → 0.643 for
section450.

- **Diminishing returns:** going from bge-small to Qwen3-0.6B (18× the parameters) adds
  6 to 9 points. Going from 0.6B to 4B (another 7×) adds 1 to 3 points, and only the
  paragraph gain is statistically clear.
- **Hybrid still hurts:** it lowers the 4B model's recall as well, by 4 to 4.5 points.
- **Cost:** on the GPU, encoding the test split took 891 s for 4B int8, against 443 s for
  0.6B int8 and 203 s for 0.6B fp16. The CPU cost was not measured, because
  bitsandbytes int8 runs only on GPUs. Scaling the 0.6B figure by parameter count gives
  roughly 0.4 chunks/s, about 2 minutes to index one paper on CPU.
- **Fit for this app:** with the GPU reserved for the LLM, 4B does not fit the
  production setup. On a machine with a spare GPU it would be the best choice.

## Reproduce

```bash
cd src/backend
HF_HUB_OFFLINE=1 ../../.venv.bench/bin/python -m evaluation.chunking_bench.run --split test \
  --chunkers prod_s2b,paragraph,section450 \
  --retrievers dense:bge-small,hybrid_norm:bge-small,dense:bge-base-inst,hybrid_norm:bge-base-inst,dense:qwen3-0.6b,hybrid_norm:qwen3-0.6b
# 4B and the int8 control (needs bitsandbytes and a CUDA GPU)
HF_HUB_OFFLINE=1 ../../.venv.bench/bin/python -m evaluation.chunking_bench.run --split test \
  --chunkers paragraph,section450 \
  --retrievers dense:qwen3-0.6b-int8,hybrid_norm:qwen3-0.6b-int8,dense:qwen3-4b-int8,hybrid_norm:qwen3-4b-int8
CUDA_VISIBLE_DEVICES= ../../.venv.bench/bin/python -m evaluation.chunking_bench.embed_cost --threads 4
```

## PyTorch vs ONNX Runtime on CPU (2026-12-09)

`embed_onnx.py` runs on a Ryzen 7 8845H (Zen 4, AVX-512 VNNI) with 4 threads, on the same
256 paragraph chunks and 30 queries as `embed_cost.py`. Every variant uses the same
tokenizer, CLS pooling and L2 normalization. Variants:

- **ONNX fp32:** the `onnx/model.onnx` that BAAI publishes with the model.
- **ONNX O3:** the same graph after `onnxruntime.transformers.optimizer` (fused attention,
  GELU and LayerNorm).
- **ONNX int8:** dynamic weight quantization with `onnxruntime.quantization.quantize_dynamic`.

Results: `results/chunking_bench/embed_onnx_cpu.json`.

| Model | Variant | Chunks/s (batch 32) | Query ms (p50) | File MB | Cosine vs PyTorch (mean / min) |
|---|---|---|---|---|---|
| bge-small | PyTorch fp32 | 24.1 | 10.9 | 133 | 1 |
| bge-small | ONNX fp32 | 33.7 | 3.4 | 133 | 1.0000 |
| bge-small | ONNX O3 | 36.3 | 2.9 | 133 | 1.0000 |
| bge-small | **ONNX int8** | **66.6** | **1.8** | **34** | 0.980 / 0.954 |
| bge-base | PyTorch fp32 | 7.4 | 31.3 | 436 | 1 |
| bge-base | ONNX fp32 | 10.2 | 12.1 | 436 | 1.0000 |
| bge-base | ONNX O3 | 10.6 | 11.5 | 436 | 1.0000 |
| bge-base | **ONNX int8** | **27.2** | **5.5** | **110** | 0.977 / 0.958 |

**Speed:**

- **Single query, fp32:** ONNX is 2.6–3.2x faster than PyTorch with no change in the
  vectors. Short inputs are dominated by framework overhead, which ONNX Runtime removes.
- **Batched indexing, fp32:** the gain is smaller, about 1.4x. Large batches are
  matmul-bound in both runtimes.
- **O3 graph fusion:** adds only 5–15%.
- **int8:** indexing is 2.8–3.7x faster than PyTorch, a query is 5.7–6x faster, and the
  model file is 4x smaller.

**Quality:** int8 moves the vectors (mean cosine 0.98), so retrieval was re-run on the
whole test split (1,309 questions) with bge-small int8. The comparison is paired
bootstrap against PyTorch (`evaluate.paired_bootstrap`).

| Setup | Recall@1024: PyTorch → int8 | Δ [95% CI] | Recall@2048 Δ [95% CI] |
|---|---|---|---|
| Paragraph chunks, dense | 0.738 → 0.734 | −0.005 [−0.017, +0.008] | +0.002 [−0.007, +0.012] |
| Production (prod_s2b, hybrid) | 0.516 → 0.513 | −0.003 [−0.018, +0.011] | −0.001 [−0.014, +0.011] |

At the working budgets there is no significant loss. At the smallest budget the point
estimate drops by 1.4 points (recall@256 for dense paragraph: 0.433 → 0.419), so
quantization slightly perturbs the top of the ranking.

Production embeds with TEI on CPU. Whether TEI uses its ONNX Runtime backend for this
model, and whether int8 can be served through it, has not been checked yet.

```bash
CUDA_VISIBLE_DEVICES= python -m evaluation.chunking_bench.embed_onnx speed --threads 4
CUDA_VISIBLE_DEVICES= python -m evaluation.chunking_bench.embed_onnx quality --model bge-small --variant onnx-int8
```
