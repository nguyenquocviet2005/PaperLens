"""Retrievers: BM25, dense, weighted-RRF hybrid, cross-encoder rerank, ColBERT, late chunking.

All retrieval is per paper (PaperLens answers over one selected paper), so every index
is a tiny brute-force index and the ranking is exact.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .chunkers import Unit
from .data import Paper

# ---------------------------------------------------------------- BM25

_WORD = re.compile(r"\w+")
_STOP = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this "
    "these those it its we our they their which what how do does did can could would should "
    "has have had not no into than then there".split()
)


def tok_ws(text: str) -> list[str]:
    """LangChain BM25Retriever default preprocessing (what production uses)."""
    return text.split()


def tok_norm(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def bm25_scores(units: list[Unit], queries: list[str], tokenizer) -> np.ndarray:
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([tokenizer(u.search_text) or ["_"] for u in units])
    return np.stack([bm.get_scores(tokenizer(q)) for q in queries])


# ---------------------------------------------------------------- dense

MODELS = {
    "bge-small": dict(name="BAAI/bge-small-en-v1.5", query_prompt=None),
    "bge-small-inst": dict(
        name="BAAI/bge-small-en-v1.5",
        query_prompt="Represent this sentence for searching relevant passages: ",
    ),
    "bge-base-inst": dict(
        name="BAAI/bge-base-en-v1.5",
        query_prompt="Represent this sentence for searching relevant passages: ",
    ),
    "qwen3-0.6b": dict(name="Qwen/Qwen3-Embedding-0.6B", query_prompt_name="query", max_seq=1024),
    # 4B in fp16 (~8 GB) does not fit an 8 GB GPU; int8 weights (bitsandbytes) take ~4.5 GB.
    "qwen3-0.6b-int8": dict(name="Qwen/Qwen3-Embedding-0.6B", query_prompt_name="query",
                            max_seq=1024, int8=True),  # control: what int8 alone costs
    "qwen3-4b-int8": dict(name="Qwen/Qwen3-Embedding-4B", query_prompt_name="query", max_seq=1024,
                          int8=True),
}


@lru_cache(maxsize=2)
def st_model(name: str, max_seq: int | None = None, int8: bool = False):
    import torch
    from sentence_transformers import SentenceTransformer

    kwargs = {}
    if "Qwen3" in name:
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    if int8:
        from transformers import BitsAndBytesConfig

        kwargs["model_kwargs"]["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["model_kwargs"]["device_map"] = "cuda"
    m = SentenceTransformer(name, device="cuda", **kwargs)
    if max_seq:
        m.max_seq_length = max_seq
    return m


def encode(model_key: str, texts: list[str], is_query: bool, batch_size: int = 64) -> np.ndarray:
    spec = MODELS[model_key]
    m = st_model(spec["name"], spec.get("max_seq"), spec.get("int8", False))
    kwargs = {}
    if is_query and spec.get("query_prompt"):
        kwargs["prompt"] = spec["query_prompt"]
    if is_query and spec.get("query_prompt_name"):
        kwargs["prompt_name"] = spec["query_prompt_name"]
    bs = (4 if spec.get("int8") else 16) if "Qwen3" in spec["name"] else batch_size
    return m.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True, **kwargs)


# ---------------------------------------------------------------- fusion


def rrf(rank_lists: list[np.ndarray], weights: list[float], c: int = 60) -> np.ndarray:
    """Weighted reciprocal-rank fusion, as in LangChain's EnsembleRetriever."""
    n = len(rank_lists[0])
    score = np.zeros(n)
    for ranks, w in zip(rank_lists, weights):
        pos = np.empty(n)
        pos[ranks] = np.arange(1, n + 1)
        score += w / (pos + c)
    return np.argsort(-score, kind="stable")


def order(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


# ---------------------------------------------------------------- rerank


@lru_cache(maxsize=1)
def reranker():
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512,
                        model_kwargs={"torch_dtype": torch.float16})


def rerank(ranking: np.ndarray, units: list[Unit], query: str, top_n: int = 30,
           use_returned_text: bool = False, paper: Paper | None = None) -> np.ndarray:
    head = list(ranking[:top_n])
    if use_returned_text and paper is not None:
        texts = [" ".join(paper.doc[a:b] for a, b in units[i].spans) for i in head]
    else:
        texts = [units[i].search_text for i in head]
    scores = reranker().predict([(query, t) for t in texts], batch_size=32, show_progress_bar=False)
    reordered = [head[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
    return np.array(reordered + list(ranking[top_n:]))


# ---------------------------------------------------------------- ColBERT


@lru_cache(maxsize=1)
def colbert():
    from pylate import models

    return models.ColBERT(model_name_or_path="colbert-ir/colbertv2.0", device="cuda",
                          document_length=300)


def colbert_scores(units: list[Unit], queries: list[str]) -> np.ndarray:
    import torch

    m = colbert()
    docs = m.encode([u.search_text for u in units], is_query=False, batch_size=32,
                    show_progress_bar=False)
    qs = m.encode(queries, is_query=True, batch_size=32, show_progress_bar=False)
    out = np.zeros((len(queries), len(units)), dtype=np.float32)
    with torch.no_grad():
        for qi, q in enumerate(qs):
            qt = torch.as_tensor(q, device="cuda")
            for di, d in enumerate(docs):
                sim = qt @ torch.as_tensor(d, device="cuda").T
                out[qi, di] = sim.max(dim=1).values.sum().item()
    return out


# ---------------------------------------------------------------- late chunking

# Native transformers architecture (ModernBERT), mean pooling, 8192-token context.
# jina-embeddings-v2 (the original late-chunking model) needs trust_remote_code; not used.
LATE_MODEL = "nomic-ai/modernbert-embed-base"
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


@lru_cache(maxsize=1)
def late_model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LATE_MODEL)
    model = AutoModel.from_pretrained(LATE_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    return tok, model


def _mean_pool_spans(paper: Paper, units: list[Unit], window_tokens: int = 8192,
                     stride: int = 6144) -> np.ndarray:
    import torch

    tok, model = late_model()
    prefix_ids = tok(DOC_PREFIX, add_special_tokens=False)["input_ids"]
    enc = tok(paper.doc, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    offs = np.array(enc["offset_mapping"])
    starts = offs[:, 0]
    out = np.zeros((len(units), model.config.hidden_size), dtype=np.float32)
    done = np.zeros(len(units), dtype=bool)
    win_start = 0
    room = window_tokens - 2 - len(prefix_ids)
    while True:
        win_end = min(len(ids), win_start + room)
        with torch.no_grad():
            inp = torch.tensor(
                [[tok.cls_token_id, *prefix_ids, *ids[win_start:win_end], tok.sep_token_id]],
                device="cuda",
            )
            hidden = model(input_ids=inp).last_hidden_state[0, 1 + len(prefix_ids) : -1]
            hidden = hidden.float().cpu().numpy()
        lo_char = starts[win_start]
        hi_char = offs[win_end - 1, 1]
        last = win_end >= len(ids)
        for ui, u in enumerate(units):
            if done[ui]:
                continue
            a, b = u.own_span
            if a >= lo_char and (b <= hi_char or last):
                sel = (starts[win_start:win_end] >= a) & (starts[win_start:win_end] < b)
                if sel.any():
                    out[ui] = hidden[sel].mean(axis=0)
                    done[ui] = True
        if last:
            break
        win_start += stride
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


def late_chunk_embeddings(paper: Paper, units: list[Unit]) -> np.ndarray:
    return _mean_pool_spans(paper, units)


def late_naive(texts: list[str], is_query: bool) -> np.ndarray:
    """Same model, each chunk encoded on its own (the late-chunking control)."""
    import torch

    tok, model = late_model()
    prefix = QUERY_PREFIX if is_query else DOC_PREFIX
    texts = [prefix + t for t in texts]
    vecs = []
    for i in range(0, len(texts), 32):
        batch = tok(texts[i : i + 32], padding=True, truncation=True, max_length=8192,
                    return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1)
        vecs.append(torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
    return np.concatenate(vecs)
