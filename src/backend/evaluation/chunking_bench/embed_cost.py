"""CPU cost of each embedding model, as production runs it (TEI on CPU, GPU kept for the LLM).

Measures, on the same real QASPER paragraph chunks:
  * indexing throughput: chunks per second, batch 32 (what an upload waits for)
  * query latency: one question at a time, median of 30 (what every question waits for)
  * index size per chunk (float32 vectors)

    python -m evaluation.chunking_bench.embed_cost --threads 4
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import time

from . import index as I
from .data import ROOT

CACHE = ROOT / "runtime" / "outputs" / "chunking_bench_cache" / "test"
OUT = ROOT / "src" / "backend" / "evaluation" / "results" / "chunking_bench" / "embed_cost_cpu.json"
MODELS = ["bge-small", "bge-base-inst", "qwen3-0.6b"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=256)
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(args.threads)
    units = pickle.loads((CACHE / "units_paragraph.pkl").read_bytes())
    texts = [u.search_text for us in units.values() for u in us][: args.chunks]
    queries = ["What datasets are used for experiments?", "How big is the ANTISCAM dataset?",
               "Which baselines do they compare against?"] * 10
    results = {"threads": args.threads, "chunks": len(texts), "models": {}}
    for key in MODELS:
        spec = I.MODELS[key]
        model = SentenceTransformer(spec["name"], device="cpu")
        if spec.get("max_seq"):
            model.max_seq_length = spec["max_seq"]
        qkw = {}
        if spec.get("query_prompt"):
            qkw["prompt"] = spec["query_prompt"]
        if spec.get("query_prompt_name"):
            qkw["prompt_name"] = spec["query_prompt_name"]
        model.encode(texts[:8], batch_size=8)  # warm-up
        t0 = time.perf_counter()
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True)
        index_s = time.perf_counter() - t0
        lat = []
        for q in queries:
            t = time.perf_counter()
            model.encode([q], normalize_embeddings=True, **qkw)
            lat.append((time.perf_counter() - t) * 1000)
        results["models"][key] = {
            "name": spec["name"],
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6),
            "dim": int(vecs.shape[1]),
            "chunks_per_s": round(len(texts) / index_s, 1),
            "query_ms_median": round(statistics.median(lat), 1),
            "bytes_per_chunk": int(vecs.shape[1]) * 4,
        }
        print(key, results["models"][key], flush=True)
        del model
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
