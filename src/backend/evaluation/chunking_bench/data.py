"""QASPER loader: papers as one canonical text with paragraph spans, gold evidence as spans.

Each paper becomes a single string (abstract, then every paragraph, joined by blank lines)
so that every chunker and every metric works in the same coordinate system: character
spans of that string. A question's gold evidence is the set of spans of the paragraphs
an annotator marked; table/figure evidence ("FLOAT SELECTED") is dropped because QASPER
has no table text, and questions left without text evidence are skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
QASPER_DIR = ROOT / "runtime" / "data" / "qasper"
SEP = "\n\n"


@dataclass
class Paragraph:
    section_path: tuple[str, ...]
    text: str
    start: int
    end: int


@dataclass
class Paper:
    paper_id: str
    title: str
    doc: str
    paragraphs: list[Paragraph]


@dataclass
class Question:
    qid: str
    paper_id: str
    question: str
    # One list of gold spans per annotator; scoring takes the best annotator.
    gold: list[list[tuple[int, int]]] = field(default_factory=list)


_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _build_paper(paper_id: str, raw: dict) -> Paper:
    items: list[tuple[tuple[str, ...], str]] = []
    if (raw.get("abstract") or "").strip():
        items.append((("Abstract",), raw["abstract"].strip()))
    for section in raw.get("full_text") or []:
        name = section.get("section_name") or ""
        path = tuple(p.strip() for p in name.split(":::") if p.strip()) or ("Untitled",)
        for para in section.get("paragraphs") or []:
            if para and para.strip():
                items.append((path, para.strip()))
    paragraphs: list[Paragraph] = []
    parts: list[str] = []
    cursor = 0
    for path, text in items:
        if parts:
            cursor += len(SEP)
        paragraphs.append(Paragraph(path, text, cursor, cursor + len(text)))
        parts.append(text)
        cursor += len(text)
    return Paper(paper_id, raw.get("title") or paper_id, SEP.join(parts), paragraphs)


def _locate(paper: Paper, evidence: str, by_text: dict[str, Paragraph], norm_doc: tuple[str, list[int]]):
    ev = evidence.strip()
    if ev in by_text:
        p = by_text[ev]
        return (p.start, p.end)
    idx = paper.doc.find(ev)
    if idx >= 0:
        return (idx, idx + len(ev))
    # Whitespace-normalized match, mapped back to original offsets.
    ndoc, nmap = norm_doc
    nev = _norm(ev)
    idx = ndoc.find(nev) if nev else -1
    if idx >= 0:
        return (nmap[idx], nmap[idx + len(nev) - 1] + 1)
    return None


def _normalized_with_map(doc: str) -> tuple[str, list[int]]:
    out: list[str] = []
    mapping: list[int] = []
    prev_space = True
    for i, ch in enumerate(doc):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                mapping.append(i)
            prev_space = True
        else:
            out.append(ch)
            mapping.append(i)
            prev_space = False
    return "".join(out), mapping


def load_split(split: str, limit_papers: int | None = None) -> tuple[list[Paper], list[Question], dict]:
    raw = json.loads((QASPER_DIR / f"qasper-{split}-v0.3.json").read_text(encoding="utf-8"))
    papers: list[Paper] = []
    questions: list[Question] = []
    stats = {"evidence": 0, "located": 0, "float_only_or_unanswerable_questions": 0}
    for paper_id, entry in list(raw.items())[: limit_papers or None]:
        paper = _build_paper(paper_id, entry)
        by_text = {p.text: p for p in paper.paragraphs}
        norm_doc = _normalized_with_map(paper.doc)
        papers.append(paper)
        for qa in entry.get("qas") or []:
            gold: list[list[tuple[int, int]]] = []
            for ans in qa.get("answers") or []:
                a = ans.get("answer") or {}
                if a.get("unanswerable"):
                    continue
                spans = []
                for ev in a.get("evidence") or []:
                    if "FLOAT SELECTED" in ev or not ev.strip():
                        continue
                    stats["evidence"] += 1
                    span = _locate(paper, ev, by_text, norm_doc)
                    if span:
                        stats["located"] += 1
                        spans.append(span)
                if spans:
                    gold.append(spans)
            if gold:
                questions.append(Question(qa["question_id"], paper_id, qa["question"].strip(), gold))
            else:
                stats["float_only_or_unanswerable_questions"] += 1
    stats["papers"] = len(papers)
    stats["questions"] = len(questions)
    return papers, questions, stats
