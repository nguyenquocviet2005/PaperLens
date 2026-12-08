# LLM serving under concurrent users (2026-12-09)

How the production LLM (Qwen3-8B Q4_K_M, `qwen3-8b-local`) behaves on the local
machine as concurrent users increase, in three Ollama serving configurations.
The scripts are [`inference_load.py`](../../inference_load.py) and
[`inference_load.sh`](../../inference_load.sh).

## Setup

- **Hardware and server:** RTX 4060 Laptop (8 GB), Ollama 0.9.0. The tests ran on a
  private server on port 11435, so the system Ollama service was not touched.
- **Prompt:** the production grounded-QA system prompt plus real QASPER evidence
  (median 3,514 prompt tokens) and a question. Output is capped at 256 tokens, with a
  median of about 60. The production structured call produced about 125.
- **Context:** `num_ctx` 6144 per request, streamed, temperature 0.
- **Load:** concurrency 1, 2, 4 and 8, with max(8, 2 × concurrency) requests per level,
  each with a different question.
- **Timings:** queue time is wall time minus the server's prefill, decode and load time.

## Configurations and where the model ended up

| Config | Ollama settings | Memory needed | Placement |
|---|---|---|---|
| p1 | `NUM_PARALLEL=1` | 7.0 GB | 100% GPU |
| p4 | `NUM_PARALLEL=4`, f16 KV cache | 11 GB | **31% CPU / 69% GPU** |
| p4_q8kv | `NUM_PARALLEL=4`, flash attention, q8_0 KV cache | 8.5 GB | 6% CPU / 94% GPU |

The memory needs match a back-of-envelope estimate. The KV cache costs
2 × 36 layers × 8 KV heads × 128 dims × 2 bytes ≈ 147 KB per token, so 4 slots ×
6,144 tokens ≈ 3.6 GB on top of 5.2 GB of weights. That does not fit in 8 GB.

## Results

| Config | Concurrent users | Req/min | TTFT p50 / p95 (s) | Total p50 / p95 (s) | Decode tok/s per request |
|---|---|---|---|---|---|
| p1 | 1 | 13.0 | 2.7 / 3.2 | 4.4 / 6.6 | 33 |
| p1 | 2 | 12.8 | 7.3 / 8.7 | 8.8 / 10.8 | 33 |
| p1 | 4 | 12.6 | 17.0 / 19.3 | 18.6 / 20.5 | 33 |
| p1 | 8 | 11.6 | 35.1 / 40.3 | 36.9 / 44.1 | 33 |
| p4 | 1 | 6.6 | 4.0 / 4.6 | 8.0 / 13.8 | 14 |
| p4 | 2 | 6.2 | 6.7 / 8.7 | 15.1 / 34.2 | 6 |
| p4 | 4 | 4.6 | 16.7 / 24.1 | 43.2 / 97.0 | 2 |
| p4 | 8 | 3.9 | 74.0 / 87.4 | 113.8 / 150.7 | 2 |
| p4_q8kv | 1 | 13.7 | 2.0 / 2.3 | 3.9 / 6.3 | 28 |
| p4_q8kv | 2 | **15.2** | 2.9 / 4.0 | 6.4 / 14.4 | 14 |
| p4_q8kv | 4 | 13.8 | 6.3 / 9.5 | 14.3 / 32.4 | 7 |
| p4_q8kv | 8 | 12.1 | **23.4** / 30.8 | 37.9 / 42.8 | 6 |

Prefill runs at about 1,400 tok/s (1,800 with flash attention). A 3.5k-token prompt
therefore takes 2 to 2.5 s before the first token.

## Findings

1. **One GPU serves about 13 requests a minute, whatever the configuration.**
   - **Single slot (p1):** throughput stays flat and latency grows linearly, because
     requests just queue. At 8 concurrent users, the median wait for the first token is
     35 s.
   - **Under a 10 s p95 SLO**, this machine serves about one user at a time.
2. **The workload is prefill-heavy, so batching barely helps.** Each request reads
   about 3,500 tokens and writes about 60, which keeps the GPU busy with compute-bound
   prefill. With 4 slots and a KV cache that fits (p4_q8kv), throughput rises only
   from 12.8 to 15.2 req/min. Aggregate decode stays near 16 tok/s at every level.
3. **Slots without memory are worse than no slots.** With the f16 KV cache, 4 slots need
   11 GB, so 31% of the model runs on the CPU. Throughput halves, and p95 reaches 97 s
   at 4 users. More parallelism only helps if the KV cache fits.
4. **KV-cache quantization plus flash attention is the useful change on this GPU.**
   - **Memory:** the q8_0 KV cache and flash attention make 4 slots almost fit (94% on
     the GPU).
   - **Latency:** at 8 users, TTFT p50 drops from 35 s to 23 s and total p95 from 44 s
     to 43 s. Users share the GPU instead of waiting in line.
   - **Single user:** TTFT falls from 2.7 to 2.0 s because flash attention speeds up
     prefill. Decode is slightly slower (28 vs 33 tok/s) because 6% of the model sits on
     the CPU.

## What would move the numbers (not measured here)

- **Shorter context:** prefill cost scales with prompt length. Evidence recall at 2,048
  tokens is 0.92 with the best retrieval setup (`chunking_bench/EMBEDDINGS.md`).
  Halving the evidence budget should roughly halve TTFT and close to double capacity.
  This is the cheapest lever, and it should be checked against answer correctness.
- **Prefix caching:** the system prompt is shared, but it is only about 200 of 3,500
  tokens. It helps little here. It helps much more in multi-turn chats over the same
  paper, where the evidence repeats.
- **More GPUs:** capacity scales with replicas behind a queue, using
  rate limits and load shedding (HTTP 429) rather than unbounded waits.

## vLLM on the same GPU (measured 2026-12-09)

vLLM 0.35 serving `Qwen/Qwen3-8B-AWQ` (4-bit AWQ) on the same RTX 4060 8 GB, same
prompts and client (`--api openai`), thinking disabled, prefix caching off (the levels
reuse prompts, so a cache would inflate later levels). Result: `vllm_awq_fp8kv.json`.

Fitting it took several tries; the memory split vLLM reports is
weights 5.76 GiB, peak activation 1.16 GiB, CUDA graphs 0.05 GiB:

- default settings leave 0.06 GiB for the KV cache, so it refuses to start;
- the fp8 KV cache needs FlashInfer, which compiles kernels with `nvcc`; the CUDA toolkit
  came from pip (`nvidia-cuda-nvcc`, `CUDA_HOME` pointed at it);
- the working launch sets the KV cache size directly. Its 8,640 tokens hold about two
  3.5k-token RAG requests at once:

```bash
CUDA_HOME=.venv.vllm/lib/python3.12/site-packages/nvidia/cu13 \
vllm serve Qwen/Qwen3-8B-AWQ --served-model-name qwen3-8b-awq --port 8001 \
  --max-model-len 6144 --kv-cache-memory 640000000 --kv-cache-dtype fp8 \
  --max-num-seqs 4 --max-num-batched-tokens 512 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4]}'
```

| Users | Ollama 1 slot (req/min, TTFT p50, total p95) | Ollama 4 slots q8 KV | vLLM AWQ, fp8 KV |
|---|---|---|---|
| 1 | 13.0, 2.7 s, 6.6 s | 13.7, 2.0 s, 6.3 s | **16.4**, 2.3 s, **4.9 s** |
| 2 | 12.8, 7.3 s, 10.8 s | 15.2, 2.9 s, 14.4 s | **19.6**, 2.4 s, **8.7 s** |
| 4 | 12.6, 17.0 s, 20.5 s | 13.8, 6.3 s, 32.4 s | **20.3**, 8.7 s, **15.1 s** |
| 8 | 11.6, 35.1 s, 44.1 s | 12.1, 23.4 s, 42.8 s | **18.0**, 19.8 s, **27.6 s** |

- **Throughput:** vLLM peaks at about 20 req/min against about 15 for Ollama, roughly
  1.35–1.6x at 2 to 8 users.
- **Tail latency:** the gain is largest here. At 8 users total p95 is 28 s against 43–44 s.
- **Decode:** single-stream decode is 45 tok/s against 33 tok/s.
- **Why:** continuous batching with chunked prefill keeps decoding running while other
  prompts prefill, instead of either queueing them (1 slot) or splitting the GPU into
  fixed slots.
- **Ceiling:** the gain is bounded by the KV cache. Only about two requests fit, so
  4 and 8 users still queue.

Caveats:

- **Weights are not identical:** AWQ and Ollama's Q4_K_M are different 4-bit
  quantizations of the same model.
- **Output lengths differ:** median output is 46–95 tokens for vLLM vs 50–80 for Ollama.
  Request rates are only roughly comparable; decode tok/s is the cleaner figure.
- **Quality not re-checked:** answer quality under AWQ was not evaluated.
- **Small sample:** 8–16 requests per level.

## In production (2026-12-09)

The local stack now serves the LLM from vLLM with `infra/local/vllm_serve.sh`.

- **Context:** 12,288 tokens.
- **KV cache:** fp8, 1 GB, about 13.5k tokens.
- **Tool calling:** hermes parser, used by the agent.
- **Decoding:** thinking disabled; JSON-schema decoding with xgrammar and free whitespace
  disabled; generation capped at 2,048 tokens.
- **Stress test:** an 11.5k-token prompt alongside 8 concurrent users ran without OOM, at
  7.5 of 8 GB.

Answer quality on the 137 QASPER questions, same retrieval and same judge
(`qwen3-8b-local` on Ollama), with citation labels constrained to the evidence
(`LLM_CONSTRAIN_CITATIONS`):

| LLM server | Judge score [95% CI] | Correct / partial / incorrect | Token F1 | LLM fallbacks |
|---|---|---|---|---|
| Ollama, Qwen3-8B Q4_K_M | 0.752 [0.69, 0.81] | 90 / 26 / 21 | 0.256 | 6 (length) |
| vLLM, Qwen3-8B AWQ | 0.715 [0.64, 0.79] | 88 / 20 / 29 | 0.228 | 4 (length) |

**Paired difference (vLLM − Ollama):**

- **Judge score:** −0.036 [−0.10, +0.03], not significant.
- **F1:** −0.027 [−0.054, +0.002], borderline.

The likely cause is the 4-bit quantization (AWQ vs Q4_K_M), not the server. That is the
cost of the 1.4x throughput.

Without the citation enum, the AWQ model fell back on 42 of 137 questions (Ollama: 24 of
131). Most fallbacks came from copying QASPER's `BIBREF37` markers into
`used_citation_labels`. The enum plus `minItems: 1` removed all citation fallbacks. A
`maxItems` cap stops a label repeated until max_tokens.
Answers: `answer_verification/answers_qwen3-8b-awq-vllm_prod.jsonl`.
