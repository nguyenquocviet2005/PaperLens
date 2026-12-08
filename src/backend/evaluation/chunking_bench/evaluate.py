"""Budgeted context assembly and token-level evidence recall.

For each question the ranked units are turned into the context an LLM would receive:
walk the ranking, add each unit's returned spans, skip text already in the context
(overlapping windows, a parent already sent), and stop at the token budget (the last
unit is cut mid-way). Recall@B = share of the gold evidence tokens inside the first B
context tokens, best annotator. Tokens are cl100k (a modern LLM tokenizer).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

from .chunkers import Unit, token_starts
from .data import Paper, Question

BUDGETS = (256, 512, 1024, 2048, 4000)


@dataclass
class TokenIndex:
    starts: list[int]

    @classmethod
    def build(cls, paper: Paper) -> "TokenIndex":
        return cls(token_starts(paper.doc, "cl100k_base"))

    def range(self, span: tuple[int, int]) -> tuple[int, int]:
        a = bisect.bisect_left(self.starts, span[0])
        b = bisect.bisect_left(self.starts, span[1])
        return a, b

    def __len__(self) -> int:
        return len(self.starts)


def context_tokens(ranking, units: list[Unit], tix: TokenIndex, max_budget: int) -> np.ndarray:
    """Token indices in the order they enter the context, up to max_budget."""
    used = np.zeros(len(tix), dtype=bool)
    added: list[np.ndarray] = []
    total = 0
    seen_groups: set[str] = set()
    for ui in ranking:
        u = units[ui]
        if u.group is not None:
            if u.group in seen_groups:
                continue
            seen_groups.add(u.group)
        for span in u.spans:
            a, b = tix.range(span)
            idx = np.arange(a, b)
            idx = idx[~used[idx]]
            if not len(idx):
                continue
            take = idx[: max_budget - total]
            used[take] = True
            added.append(take)
            total += len(take)
            if total >= max_budget:
                return np.concatenate(added)
    return np.concatenate(added) if added else np.zeros(0, dtype=np.int64)


def gold_masks(q: Question, tix: TokenIndex) -> list[np.ndarray]:
    masks = []
    for spans in q.gold:
        m = np.zeros(len(tix), dtype=bool)
        for s in spans:
            a, b = tix.range(s)
            m[a:b] = True
        if m.any():
            masks.append(m)
    return masks


def score_question(order_tokens: np.ndarray, masks: list[np.ndarray], budgets=BUDGETS) -> dict:
    out = {}
    for B in budgets:
        ctx = order_tokens[:B]
        best_recall, any_hit = 0.0, 0.0
        for m in masks:
            inside = m[ctx].sum()
            best_recall = max(best_recall, inside / m.sum())
        out[f"recall@{B}"] = float(best_recall)
        # "Answerable": at least half of some annotator's evidence is in context.
        out[f"hit50@{B}"] = float(best_recall >= 0.5)
    return out


def summarize(per_q: list[dict]) -> dict:
    keys = [k for k in per_q[0] if "@" in k]
    return {k: round(float(np.mean([r[k] for r in per_q])), 4) for k in keys}


def paired_bootstrap(a: list[dict], b: list[dict], key: str, n: int = 2000, seed: int = 0) -> dict:
    """Mean difference b - a with a 95% CI, resampling papers (questions are clustered)."""
    rng = np.random.default_rng(seed)
    by_paper: dict[str, list[float]] = {}
    amap = {r["qid"]: r for r in a}
    for r in b:
        if r["qid"] in amap:
            by_paper.setdefault(r["paper_id"], []).append(r[key] - amap[r["qid"]][key])
    papers = list(by_paper)
    sums = np.array([sum(by_paper[p]) for p in papers])
    counts = np.array([len(by_paper[p]) for p in papers])
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(papers), len(papers))
        diffs.append(sums[idx].sum() / counts[idx].sum())
    diffs = np.array(diffs)
    return {
        "delta": round(float(sums.sum() / counts.sum()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_le_0": round(float((diffs <= 0).mean()), 4),
    }
