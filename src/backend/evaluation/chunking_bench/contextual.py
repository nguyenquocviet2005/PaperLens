"""Contextual Retrieval (Anthropic, 2024) with a small local model.

For every chunk, an LLM reads the whole paper and the chunk and writes 1-2 sentences
situating the chunk; that context is prepended to the chunk before embedding and BM25.
The original uses Claude; here Qwen2.5-1.5B-Instruct runs locally (no API cost), so the
results are a lower bound on what the technique gives with a strong model.

    python -m evaluation.chunking_bench.contextual --split test --chunker section450 --limit 100
"""

from __future__ import annotations

import argparse
import json
import time

from .chunkers import Unit
from .data import Paper, load_split

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_DOC_TOKENS = 6000

# Anthropic's published contextualizer prompt.
PROMPT = (
    "<document>\n{doc}\n</document>\n"
    "Here is the chunk we want to situate within the whole document\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context to situate this chunk within the overall document "
    "for the purposes of improving search retrieval of the chunk. Answer only with the "
    "succinct context and nothing else."
)


def _cache_path(split: str, chunker: str):
    from .run import CACHE

    return CACHE / split / f"contexts_{chunker}.json"


def load_contexts(split: str, chunker: str) -> dict[str, list[str]]:
    path = _cache_path(split, chunker)
    return json.loads(path.read_text()) if path.exists() else {}


def contextualize(paper: Paper, units: list[Unit], contexts: list[str]) -> list[Unit]:
    return [
        Unit(f"{ctx.strip()}\n\n{u.search_text}" if ctx.strip() else u.search_text,
             u.own_span, u.spans, u.group, {**u.meta, "contextual": True})
        for u, ctx in zip(units, contexts)
    ]


def generate(split: str, chunker: str, limit: int, batch: int = 6, max_new: int = 80) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .run import build_units

    papers, questions, _ = load_split(split, limit)
    wanted = {q.paper_id for q in questions}
    papers = [p for p in papers if p.paper_id in wanted]
    units = build_units(chunker, split, papers)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    out = load_contexts(split, chunker)
    path = _cache_path(split, chunker)
    t0 = time.time()
    done_chunks = 0
    for n, paper in enumerate(papers, 1):
        if paper.paper_id in out:
            continue
        ids = tok(paper.doc, add_special_tokens=False)["input_ids"][:MAX_DOC_TOKENS]
        doc = tok.decode(ids)
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(doc=doc, chunk=u.search_text)}],
                tokenize=False, add_generation_prompt=True,
            )
            for u in units[paper.paper_id]
        ]
        texts: list[str] = []
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            texts += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        out[paper.paper_id] = [t.strip() for t in texts]
        done_chunks += len(texts)
        path.write_text(json.dumps(out))
        rate = done_chunks / (time.time() - t0)
        print(f"[{n}/{len(papers)}] {paper.paper_id} chunks={len(texts)} {rate:.2f} chunks/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--chunker", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2, help="prompts per forward pass (6 OOMs on 8 GB)")
    a = ap.parse_args()
    generate(a.split, a.chunker, a.limit, batch=a.batch)
