"""OpenAI-compatible embedding server for BGE models on ONNX Runtime (CPU).

Replaces TEI in the local stack. The int8 graph is 6x faster per query than PyTorch on
this CPU with no significant change in QASPER evidence recall
(src/backend/evaluation/chunking_bench/EMBEDDINGS.md, "PyTorch vs ONNX Runtime").

  POST /v1/embeddings   {"input": str | [str], "model": ..., "encoding_format": "float"|"base64"}
  GET  /health
  GET  /metrics         Prometheus

Inputs longer than MAX_TOKENS are truncated (like TEI's --auto-truncate). Pooling is the
CLS token followed by L2 normalization, as BGE is trained and as sentence-transformers runs it.
"""

from __future__ import annotations

import base64
import os
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from tokenizers import Tokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
MODEL_ID = os.environ.get("MODEL_ID", "BAAI/bge-small-en-v1.5")
VARIANT = os.environ.get("ONNX_VARIANT", "int8")  # int8 | fp32
THREADS = int(os.environ.get("ORT_THREADS", "4"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))
MAX_BATCH = int(os.environ.get("MAX_CLIENT_BATCH", "64"))
INNER_BATCH = 32

FILES = {"int8": "model_int8.onnx", "fp32": "model.onnx"}
if VARIANT not in FILES:
    raise SystemExit(f"ONNX_VARIANT must be one of {sorted(FILES)}")

so = ort.SessionOptions()
so.intra_op_num_threads = THREADS
so.inter_op_num_threads = 1
SESSION = ort.InferenceSession(os.path.join(MODEL_DIR, FILES[VARIANT]), so,
                               providers=["CPUExecutionProvider"])
INPUTS = {i.name for i in SESSION.get_inputs()}
TOKENIZER = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
TOKENIZER.enable_truncation(MAX_TOKENS)
TOKENIZER.enable_padding(pad_id=0, pad_token="[PAD]")

REQUESTS = Counter("embed_requests_total", "Embedding requests", ["status"])
LATENCY = Histogram("embed_request_seconds", "Embedding request latency",
                    buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
BATCH = Histogram("embed_request_inputs", "Texts per request",
                  buckets=(1, 2, 4, 8, 16, 32, 64))
INPUTS_TOTAL = Counter("embed_inputs_total", "Texts embedded")
TOKENS_TOTAL = Counter("embed_tokens_total", "Tokens embedded (after truncation)")
TRUNCATED = Counter("embed_truncated_total", "Texts truncated to MAX_TOKENS")

app = FastAPI(title="bge-onnx")


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str = "float"
    dimensions: int | None = None
    user: str | None = None


def embed(texts: list[str]) -> tuple[np.ndarray, int]:
    """Length-sorted inner batches keep padding (wasted compute) low."""
    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), 0), dtype=np.float32)
    tokens = 0
    parts = []
    for s in range(0, len(texts), INNER_BATCH):
        idx = order[s : s + INNER_BATCH]
        encs = TOKENIZER.encode_batch([texts[i] for i in idx])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        tokens += int(mask.sum())
        TRUNCATED.inc(sum(1 for e in encs if e.overflowing))
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in INPUTS:
            feed["token_type_ids"] = np.zeros_like(ids)
        cls = SESSION.run(None, feed)[0][:, 0]
        parts.append((idx, cls / np.linalg.norm(cls, axis=1, keepdims=True)))
    out = np.zeros((len(texts), parts[0][1].shape[1]), dtype=np.float32)
    for idx, vecs in parts:
        out[idx] = vecs
    return out, tokens


@app.post("/v1/embeddings")
@app.post("/embeddings")
def embeddings(req: EmbeddingRequest) -> dict[str, Any]:
    started = time.perf_counter()
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts or len(texts) > MAX_BATCH:
        REQUESTS.labels("rejected").inc()
        raise HTTPException(413 if texts else 422,
                            f"send between 1 and {MAX_BATCH} inputs per request")
    try:
        vecs, tokens = embed(texts)
    except Exception:
        REQUESTS.labels("error").inc()
        raise
    data = []
    for i, v in enumerate(vecs):
        emb: Any = (base64.b64encode(v.astype("<f4").tobytes()).decode()
                    if req.encoding_format == "base64" else v.tolist())
        data.append({"object": "embedding", "index": i, "embedding": emb})
    REQUESTS.labels("ok").inc()
    BATCH.observe(len(texts))
    INPUTS_TOTAL.inc(len(texts))
    TOKENS_TOTAL.inc(tokens)
    LATENCY.observe(time.perf_counter() - started)
    return {"object": "list", "data": data, "model": req.model or MODEL_ID,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID, "variant": VARIANT}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
