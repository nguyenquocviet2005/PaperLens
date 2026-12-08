"""Chunking strategies under test.

A Unit separates what is searched from what is returned:
    search_text  - the text that is embedded / BM25-indexed
    own_span     - where search_text sits in the paper (used by late chunking)
    spans        - what the LLM receives when the unit is retrieved
For plain chunking spans == [own_span]; small-to-big returns the parent; sentence-window
returns the neighbouring sentences.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

from .data import Paper

Span = tuple[int, int]


@dataclass
class Unit:
    search_text: str
    own_span: Span
    spans: list[Span]
    group: str | None = None  # units sharing a group return the same text (dedup key)
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- tokens


@lru_cache(maxsize=4)
def _enc(name: str):
    import tiktoken

    return tiktoken.get_encoding(name)


def ntok(text: str, enc: str = "gpt2") -> int:
    return len(_enc(enc).encode(text, disallowed_special=()))


def token_starts(text: str, enc: str = "gpt2") -> list[int]:
    """Character offset at which each token starts."""
    e = _enc(enc)
    ids = e.encode(text, disallowed_special=())
    raw = text.encode("utf-8")
    # byte offset -> char offset
    byte_to_char = np.zeros(len(raw) + 1, dtype=np.int64)
    b = 0
    for ci, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        byte_to_char[b : b + n] = ci
        b += n
    byte_to_char[len(raw)] = len(text)
    starts = []
    pos = 0
    for tid in ids:
        starts.append(int(byte_to_char[min(pos, len(raw))]))
        pos += len(e.decode_single_token_bytes(tid))
    return starts


# ---------------------------------------------------------------- helpers

_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(\[\"'])")
_ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|et al|etc|vs|Fig|Figs|Eq|Eqs|Sec|Tab|al|cf|resp|approx|No|Dr|Mr|Ms)\.|\b[A-Z]\.)$")


def sentence_spans(text: str, base: int = 0) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for m in _SENT_RE.finditer(text):
        if _ABBREV.search(text[start : m.start()]):
            continue
        spans.append((base + start, base + m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((base + start, base + len(text.rstrip())))
    return [s for s in spans if s[1] > s[0]]


def locate(doc: str, piece: str, lo: int, hi: int | None = None) -> Span:
    """Find `piece` in doc[lo:hi]; tolerant of whitespace differences."""
    piece = piece.strip()
    idx = doc.find(piece, lo, hi if hi is not None else len(doc))
    if idx >= 0:
        return (idx, idx + len(piece))
    # Text that was re-joined (production merges a short last child with " "): anchor
    # on the head and the tail separately.
    head, tail = piece[:40], piece[-40:]
    idx = doc.find(head, lo)
    if idx >= 0:
        end = doc.find(tail, idx + max(0, len(piece) - 400))
        if end < 0:
            end = doc.find(tail, idx)
        return (idx, end + len(tail) if end >= 0 else min(len(doc), idx + len(piece)))
    raise ValueError(f"could not locate chunk starting {head!r}")


def _recursive_splitter(size: int, overlap: int):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )


def _split_located(doc: str, span: Span, size: int, overlap: int) -> list[Span]:
    text = doc[span[0] : span[1]]
    if ntok(text) <= size:
        return [span]
    out, cursor = [], span[0]
    for piece in _recursive_splitter(size, overlap).split_text(text):
        # Overlapping pieces start before the previous end: search back ~10 chars/token.
        s = locate(doc, piece, max(span[0], cursor - overlap * 10), span[1])
        out.append(s)
        cursor = s[1]
    return out


def section_of(paper: Paper, pos: int) -> tuple[str, ...]:
    starts = [p.start for p in paper.paragraphs]
    i = max(0, bisect.bisect_right(starts, pos) - 1)
    return paper.paragraphs[i].section_path


def _plain(paper: Paper, spans: list[Span], name: str) -> list[Unit]:
    return [Unit(paper.doc[a:b], (a, b), [(a, b)], meta={"chunker": name}) for a, b in spans]


# ---------------------------------------------------------------- chunkers


def fixed_tokens(paper: Paper, size: int = 256, overlap: int = 0) -> list[Unit]:
    """Fixed token windows over the whole paper, ignoring all structure."""
    starts = token_starts(paper.doc)
    step = max(1, size - overlap)
    spans = []
    for i in range(0, len(starts), step):
        a = starts[i]
        j = min(len(starts), i + size)
        b = starts[j] if j < len(starts) else len(paper.doc)
        spans.append((a, b))
        if j >= len(starts):
            break
    return _plain(paper, spans, f"fixed{size}o{overlap}")


def recursive(paper: Paper, size: int = 450, overlap: int = 55) -> list[Unit]:
    """LangChain recursive splitter over the whole paper (crosses section boundaries)."""
    return _plain(paper, _split_located(paper.doc, (0, len(paper.doc)), size, overlap), f"recursive{size}")


def paragraph(paper: Paper, max_tokens: int = 450) -> list[Unit]:
    spans = []
    for p in paper.paragraphs:
        spans += _split_located(paper.doc, (p.start, p.end), max_tokens, 50)
    return _plain(paper, spans, "paragraph")


def section_aware(paper: Paper, max_tokens: int = 450) -> list[Unit]:
    """Pack whole paragraphs up to max_tokens, never crossing a section boundary.

    A section that fits is exactly one chunk; an oversized paragraph is split recursively.
    """
    spans: list[Span] = []
    cur: Span | None = None
    cur_tok = 0
    cur_sec = None
    for p in paper.paragraphs:
        t = ntok(p.text)
        if cur is not None and (p.section_path != cur_sec or cur_tok + t > max_tokens):
            spans.append(cur)
            cur, cur_tok = None, 0
        cur_sec = p.section_path
        if t > max_tokens:
            spans += _split_located(paper.doc, (p.start, p.end), max_tokens, 50)
            continue
        cur = (p.start, p.end) if cur is None else (cur[0], p.end)
        cur_tok += t
    if cur is not None:
        spans.append(cur)
    return _plain(paper, spans, f"section{max_tokens}")


def sentence_window(paper: Paper, window: int = 2) -> list[Unit]:
    """Index single sentences; return the sentence plus `window` neighbours on each side
    (LlamaIndex SentenceWindowNodeParser). Windows stay inside the paragraph's section."""
    units: list[Unit] = []
    # Sentences per section so windows do not cross sections.
    by_section: list[list[Span]] = []
    last = None
    for p in paper.paragraphs:
        if p.section_path != last:
            by_section.append([])
            last = p.section_path
        by_section[-1] += sentence_spans(p.text, p.start)
    for sents in by_section:
        for i, (a, b) in enumerate(sents):
            lo = sents[max(0, i - window)][0]
            hi = sents[min(len(sents) - 1, i + window)][1]
            units.append(Unit(paper.doc[a:b], (a, b), [(lo, hi)], meta={"chunker": f"sentwin{window}"}))
    return units


def semantic(
    paper: Paper,
    embed: Callable[[list[str]], np.ndarray],
    percentile: float = 95.0,
    buffer: int = 1,
    max_tokens: int | None = 450,
) -> list[Unit]:
    """Kamradt / LangChain SemanticChunker: break where the cosine distance between
    consecutive (buffered) sentences exceeds the given percentile."""
    sents: list[Span] = []
    for p in paper.paragraphs:
        sents += sentence_spans(p.text, p.start)
    if len(sents) < 3:
        return _plain(paper, [(0, len(paper.doc))], "semantic")
    texts = [paper.doc[a:b] for a, b in sents]
    combined = [" ".join(texts[max(0, i - buffer) : i + buffer + 1]) for i in range(len(texts))]
    vecs = embed(combined)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
    threshold = np.percentile(dist, percentile)
    breaks = [i for i, d in enumerate(dist) if d > threshold]
    spans: list[Span] = []
    start = 0
    for bi in breaks + [len(sents) - 1]:
        spans.append((sents[start][0], sents[bi][1]))
        start = bi + 1
        if start >= len(sents):
            break
    if max_tokens:
        capped = []
        for s in spans:
            capped += _split_located(paper.doc, s, max_tokens, 0)
        spans = capped
    return _plain(paper, spans, f"semantic_p{int(percentile)}" + (f"_max{max_tokens}" if max_tokens else ""))


def production_small_to_big(paper: Paper, return_parents: bool = True) -> list[Unit]:
    """The deployed PaperLens chunker (app.ingestion.chunking), run unmodified."""
    from app.ingestion.chunking import ChunkingConfig, chunk_paper_document
    from app.schemas import PaperDocument, TextElement

    elements = [
        TextElement(
            element_id=f"e{i}", order=i, section_path=list(p.section_path), type="text", text=p.text
        )
        for i, p in enumerate(paper.paragraphs)
    ]
    document = PaperDocument(paper_id=paper.paper_id, filename=paper.paper_id, text_elements=elements)
    result = chunk_paper_document(document, config=ChunkingConfig())
    parent_spans: dict[str, Span] = {}
    cursor = 0
    for parent in result.parent_chunks:
        span = locate(paper.doc, parent.content, cursor)
        parent_spans[parent.metadata["parent_key"]] = span
        cursor = span[0]
    units: list[Unit] = []
    for child in result.child_chunks:
        key = child.parent_key or child.metadata.get("parent_key")
        pspan = parent_spans[key]
        own = locate(paper.doc, child.content, pspan[0], pspan[1] + 1)
        units.append(
            Unit(
                child.content,
                own,
                [pspan] if return_parents else [own],
                group=key if return_parents else None,
                meta={"chunker": "prod_s2b" if return_parents else "prod_children"},
            )
        )
    return units


def with_headers(paper: Paper, units: list[Unit]) -> list[Unit]:
    """Contextual chunk headers: prepend paper title and section path to the searched text
    (a deterministic, LLM-free form of contextual retrieval)."""
    out = []
    for u in units:
        sec = " > ".join(section_of(paper, u.own_span[0]))
        header = f"Paper: {paper.title}\nSection: {sec}\n\n"
        out.append(Unit(header + u.search_text, u.own_span, u.spans, u.group, {**u.meta, "headers": True}))
    return out
