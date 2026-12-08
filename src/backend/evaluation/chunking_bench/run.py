"""Run chunking x retrieval configurations on QASPER and write per-question results.

    python -m evaluation.chunking_bench.run --split dev --chunkers prod_s2b,section450 \
        --retrievers bm25_ws,dense:bge-small,hybrid:bge-small
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np

from . import chunkers as C
from . import index as I
from .data import ROOT, load_split
from .evaluate import BUDGETS, TokenIndex, context_tokens, gold_masks, score_question, summarize

RESULTS = ROOT / "src" / "backend" / "evaluation" / "results" / "chunking_bench"
CACHE = ROOT / "runtime" / "outputs" / "chunking_bench_cache"


def _semantic(pct, max_tokens=450):
    def fn(paper):
        return C.semantic(paper, lambda t: I.encode("bge-small", t, is_query=False), pct, 1, max_tokens)
    return fn


CHUNKERS = {
    "prod_s2b": partial(C.production_small_to_big, return_parents=True),
    "prod_children": partial(C.production_small_to_big, return_parents=False),
    "fixed128": partial(C.fixed_tokens, size=128, overlap=0),
    "fixed256": partial(C.fixed_tokens, size=256, overlap=0),
    "fixed512": partial(C.fixed_tokens, size=512, overlap=0),
    "fixed256o64": partial(C.fixed_tokens, size=256, overlap=64),
    "recursive256": partial(C.recursive, size=256, overlap=32),
    "recursive450": partial(C.recursive, size=450, overlap=55),
    "paragraph": C.paragraph,
    "section256": partial(C.section_aware, max_tokens=256),
    "section450": partial(C.section_aware, max_tokens=450),
    "sentwin1": partial(C.sentence_window, window=1),
    "sentwin2": partial(C.sentence_window, window=2),
    "sentwin3": partial(C.sentence_window, window=3),
    "semantic_p90": _semantic(90),
    "semantic_p95": _semantic(95),
    "semantic_p95_nocap": _semantic(95, None),
}


def build_units(name: str, split: str, papers) -> dict[str, list[C.Unit]]:
    base, _, suffix = name.partition("+")
    path = CACHE / split / f"units_{base}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else {}
    missing = [p for p in papers if p.paper_id not in cached]
    if missing:
        fn = CHUNKERS[base]
        cached.update({p.paper_id: fn(p) for p in missing})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cached))
    units = {p.paper_id: cached[p.paper_id] for p in papers}
    by_id = {p.paper_id: p for p in papers}
    if suffix == "hdr":
        units = {pid: C.with_headers(by_id[pid], us) for pid, us in units.items()}
    elif suffix == "ctx":
        from .contextual import contextualize, load_contexts

        contexts = load_contexts(split, base)
        missing = [p.paper_id for p in papers if p.paper_id not in contexts]
        if missing:
            raise RuntimeError(f"{len(missing)} papers have no generated contexts for {base}")
        units = {pid: contextualize(by_id[pid], us, contexts[pid]) for pid, us in units.items()}
    return units


class Runner:
    def __init__(self, split: str, limit: int | None, tag: str = ""):
        self.split = split
        self.tag = tag
        self.papers, self.questions, self.data_stats = load_split(split, limit)
        self.by_paper = {p.paper_id: p for p in self.papers}
        self.q_by_paper: dict[str, list] = {}
        for q in self.questions:
            self.q_by_paper.setdefault(q.paper_id, []).append(q)
        self.tix = {p.paper_id: TokenIndex.build(p) for p in self.papers}
        self.gold = {q.qid: gold_masks(q, self.tix[q.paper_id]) for q in self.questions}
        self._dense: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self._rank: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    # -- scores ------------------------------------------------------------
    def dense_scores(self, chunker: str, units, model: str) -> dict[str, np.ndarray]:
        key = (chunker, model)
        if key in self._dense:
            return self._dense[key]
        pids = [p for p in units if self.q_by_paper.get(p)]
        if model == "late":
            doc_vecs = {pid: I.late_chunk_embeddings(self.by_paper[pid], units[pid]) for pid in pids}
            qv = I.late_naive([q.question for q in self.questions], True)
        elif model == "late-naive":
            flat = [u.search_text for pid in pids for u in units[pid]]
            all_vecs = I.late_naive(flat, False)
            doc_vecs, i = {}, 0
            for pid in pids:
                doc_vecs[pid] = all_vecs[i : i + len(units[pid])]
                i += len(units[pid])
            qv = I.late_naive([q.question for q in self.questions], True)
        else:
            flat = [u.search_text for pid in pids for u in units[pid]]
            all_vecs = I.encode(model, flat, is_query=False)
            doc_vecs, i = {}, 0
            for pid in pids:
                doc_vecs[pid] = all_vecs[i : i + len(units[pid])]
                i += len(units[pid])
            qv = I.encode(model, [q.question for q in self.questions], is_query=True)
        q_index = {q.qid: n for n, q in enumerate(self.questions)}
        out = {}
        for pid in pids:
            for q in self.q_by_paper[pid]:
                out[q.qid] = doc_vecs[pid] @ qv[q_index[q.qid]]
        self._dense[key] = out
        return out

    def ranking(self, chunker: str, units, retriever: str) -> dict[str, np.ndarray]:
        key = (chunker, retriever)
        if key in self._rank:
            return self._rank[key]
        kind, _, arg = retriever.partition(":")
        out: dict[str, np.ndarray] = {}
        if kind in ("bm25_ws", "bm25_norm"):
            tk = I.tok_ws if kind == "bm25_ws" else I.tok_norm
            for pid, qs in self.q_by_paper.items():
                s = I.bm25_scores(units[pid], [q.question for q in qs], tk)
                for q, row in zip(qs, s):
                    out[q.qid] = I.order(row)
        elif kind == "dense":
            for qid, s in self.dense_scores(chunker, units, arg).items():
                out[qid] = I.order(s)
        elif kind in ("hybrid", "hybrid_norm"):
            # Production: BM25 0.45 / dense 0.55, weighted RRF (c=60).
            sparse = self.ranking(chunker, units, "bm25_ws" if kind == "hybrid" else "bm25_norm")
            dense = self.ranking(chunker, units, f"dense:{arg}")
            for qid in dense:
                out[qid] = I.rrf([sparse[qid], dense[qid]], [0.45, 0.55])
        elif kind == "colbert":
            for pid, qs in self.q_by_paper.items():
                s = I.colbert_scores(units[pid], [q.question for q in qs])
                for q, row in zip(qs, s):
                    out[q.qid] = I.order(row)
        elif kind in ("rerank", "rerank_ret"):
            base = self.ranking(chunker, units, arg)
            for pid, qs in self.q_by_paper.items():
                for q in qs:
                    out[q.qid] = I.rerank(base[q.qid], units[pid], q.question, 30,
                                          use_returned_text=kind == "rerank_ret",
                                          paper=self.by_paper[pid])
        else:
            raise ValueError(retriever)
        self._rank[key] = out
        return out

    # -- evaluation --------------------------------------------------------
    def evaluate(self, chunker: str, retriever: str) -> dict:
        t0 = time.time()
        units = build_units(chunker, self.split, self.papers)
        ranks = self.ranking(chunker, units, retriever)
        per_q = []
        for q in self.questions:
            ctx = context_tokens(ranks[q.qid], units[q.paper_id], self.tix[q.paper_id], max(BUDGETS))
            per_q.append({"qid": q.qid, "paper_id": q.paper_id,
                          **score_question(ctx, self.gold[q.qid])})
        all_units = [u for us in units.values() for u in us]
        sizes = [C.ntok(u.search_text) for u in all_units[:20000]]
        ret = [sum(b - a for a, b in u.spans) for u in all_units]
        result = {
            "split": self.split,
            "chunker": chunker,
            "retriever": retriever,
            "n_questions": len(per_q),
            "n_papers": len(self.papers),
            "summary": summarize(per_q),
            "units_per_paper": round(len(all_units) / len(units), 1),
            "search_tokens_mean": round(float(np.mean(sizes)), 1),
            "returned_chars_mean": round(float(np.mean(ret)), 1),
            "seconds": round(time.time() - t0, 1),
            "per_question": per_q,
        }
        out = RESULTS / f"{self.split}{self.tag}" / f"{chunker}__{retriever.replace(':', '-')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result))
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--chunkers", required=True)
    ap.add_argument("--retrievers", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="", help="results subfolder suffix, e.g. _sub100")
    args = ap.parse_args()
    runner = Runner(args.split, args.limit, args.tag)
    print("data", json.dumps(runner.data_stats), flush=True)
    for ch in args.chunkers.split(","):
        for rt in args.retrievers.split(","):
            r = runner.evaluate(ch, rt)
            s = r["summary"]
            print(f"{ch:22s} {rt:28s} units/paper={r['units_per_paper']:6.1f} "
                  f"tok={r['search_tokens_mean']:6.1f} "
                  + " ".join(f"R@{b}={s[f'recall@{b}']:.3f}" for b in BUDGETS)
                  + f"  ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
