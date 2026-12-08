"""PyTorch vs ONNX Runtime for the embedding model on CPU (where production runs it).

Variants (same tokenizer, CLS pooling and L2 normalization as BGE in sentence-transformers):
  torch      : sentence-transformers on PyTorch fp32 (the reference)
  onnx       : ONNX Runtime fp32, the `onnx/model.onnx` BAAI publishes with the model
  onnx-o3    : the same graph after onnxruntime's transformer optimizer (fused attention,
               GELU, LayerNorm, opt level 99)
  onnx-int8  : dynamic int8 quantization of the weights (onnxruntime.quantization)

Speed stage: indexing throughput (batch 32) and one-query latency at a fixed thread count,
on the same chunks as embed_cost.py, plus cosine similarity to the PyTorch vectors.
Quality stage: re-runs QASPER evidence recall on the whole test split with one variant
swapped in, to compare with the PyTorch results already in results/chunking_bench/test.

    python -m evaluation.chunking_bench.embed_onnx speed --threads 4
    python -m evaluation.chunking_bench.embed_onnx quality --variant onnx-int8
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import time
from functools import lru_cache

import numpy as np

from . import index as I
from .data import ROOT

CACHE = ROOT / "runtime" / "outputs" / "chunking_bench_cache" / "test"
ONNX_DIR = ROOT / "runtime" / "outputs" / "onnx_models"
OUT = ROOT / "src" / "backend" / "evaluation" / "results" / "chunking_bench" / "embed_onnx_cpu.json"
VARIANTS = ["torch", "onnx", "onnx-o3", "onnx-int8"]


def onnx_file(name: str, variant: str) -> str:
    """Path of the ONNX graph for a variant, building the optimized/quantized ones once."""
    from huggingface_hub import hf_hub_download

    base = hf_hub_download(name, "onnx/model.onnx")
    if variant == "onnx":
        return base
    d = ONNX_DIR / name.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"model_{variant.split('-')[1]}.onnx"
    if out.exists():
        return str(out)
    if variant == "onnx-o3":
        from onnxruntime.transformers.optimizer import optimize_model

        opt = optimize_model(base, model_type="bert", opt_level=99, use_gpu=False)
        opt.save_model_to_file(str(out))
    elif variant == "onnx-int8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(base, str(out), weight_type=QuantType.QInt8)
    else:
        raise ValueError(variant)
    return str(out)


class OrtEncoder:
    """Minimal BGE encoder on ONNX Runtime: length-sorted batches, CLS pooling, L2 norm."""

    def __init__(self, name: str, variant: str, threads: int, max_len: int = 512):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.path = onnx_file(name, variant)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(name)
        self.max_len = max_len
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 32, prompt: str | None = None) -> np.ndarray:
        if prompt:
            texts = [prompt + t for t in texts]
        order = np.argsort([-len(t) for t in texts])
        out = np.zeros((len(texts), 0), dtype=np.float32)
        chunks = []
        for s in range(0, len(texts), batch_size):
            idx = order[s : s + batch_size]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="np")
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.inputs}
            if "token_type_ids" in self.inputs and "token_type_ids" not in feed:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            cls = self.sess.run(None, feed)[0][:, 0]
            chunks.append((idx, cls / np.linalg.norm(cls, axis=1, keepdims=True)))
        out = np.zeros((len(texts), chunks[0][1].shape[1]), dtype=np.float32)
        for idx, v in chunks:
            out[idx] = v
        return out


class TorchEncoder:
    def __init__(self, name: str, threads: int):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(threads)
        self.m = SentenceTransformer(name, device="cpu")

    def encode(self, texts, batch_size=32, prompt=None):
        kw = {"prompt": prompt} if prompt else {}
        return self.m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, **kw)


def make(key: str, variant: str, threads: int):
    name = I.MODELS[key]["name"]
    return TorchEncoder(name, threads) if variant == "torch" else OrtEncoder(name, variant, threads)


def speed(args) -> None:
    units = pickle.loads((CACHE / "units_paragraph.pkl").read_bytes())
    texts = [u.search_text for us in units.values() for u in us][: args.chunks]
    queries = ["What datasets are used for experiments?", "How big is the ANTISCAM dataset?",
               "Which baselines do they compare against?"] * 10
    results = {"threads": args.threads, "chunks": len(texts), "models": {}}
    for key in args.models.split(","):
        prompt = I.MODELS[key].get("query_prompt")
        ref = None
        results["models"][key] = {}
        for variant in VARIANTS:
            enc = make(key, variant, args.threads)
            enc.encode(texts[:8], batch_size=8)  # warm-up
            t0 = time.perf_counter()
            vecs = enc.encode(texts, batch_size=32)
            index_s = time.perf_counter() - t0
            lat = []
            for q in queries:
                t = time.perf_counter()
                enc.encode([q], prompt=prompt)
                lat.append((time.perf_counter() - t) * 1000)
            ref = vecs if ref is None else ref
            cos = np.sum(ref * vecs, axis=1)
            row = {
                "chunks_per_s": round(len(texts) / index_s, 1),
                "query_ms_median": round(statistics.median(lat), 1),
                "query_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1),
                "cos_vs_torch_min": round(float(cos.min()), 5),
                "cos_vs_torch_mean": round(float(cos.mean()), 5),
                "file_mb": None if variant == "torch" else
                round(__import__("os").path.getsize(enc.path) / 1e6, 1),
            }
            results["models"][key][variant] = row
            print(key, variant, row, flush=True)
            del enc
    OUT.write_text(json.dumps(results, indent=2))


def quality(args) -> None:
    """Swap one variant in for `--model` and re-run evidence recall on the test split."""
    from .run import Runner

    key = args.model
    new_key = f"{key}-{args.variant}"
    I.MODELS[new_key] = dict(I.MODELS[key])
    prompt = I.MODELS[key].get("query_prompt")
    enc = lru_cache(maxsize=1)(lambda: make(key, args.variant, args.threads))
    orig = I.encode

    def encode(model_key, texts, is_query, batch_size=64):
        if model_key != new_key:
            return orig(model_key, texts, is_query, batch_size)
        return enc().encode(texts, batch_size=32, prompt=prompt if is_query else None)

    I.encode = encode
    r = Runner("test", None)
    for chunker, retriever in [("paragraph", f"dense:{new_key}"),
                               ("prod_s2b", f"hybrid:{new_key}")]:
        res = r.evaluate(chunker, retriever)
        print(chunker, retriever,
              {k: round(v, 4) for k, v in res["summary"].items() if k.startswith("recall@")},
              res["seconds"], "s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("speed")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--chunks", type=int, default=256)
    s.add_argument("--models", default="bge-small,bge-base-inst")
    q = sub.add_parser("quality")
    q.add_argument("--model", default="bge-small")
    q.add_argument("--variant", default="onnx-int8", choices=VARIANTS[1:])
    q.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    speed(a) if a.stage == "speed" else quality(a)


if __name__ == "__main__":
    main()
