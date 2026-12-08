"""How often does answer verification fire, and does it catch real errors?

Runs the deployed grounded-QA code (app.rag.qa.answer_paper_question, unmodified) on
QASPER questions and measures what its checks do. Only retrieval is replaced: QASPER is
not in the app database, so evidence comes from a faithful re-implementation of
app.rag.retrieval.retrieve (production small-to-big chunks, whitespace BM25 + bge-small
fused 0.45/0.55 by RRF, parents expanded, top_k=6, 4000-token budget, the production
label function).

Stages (each resumable, results under evaluation/results/answer_verification/):
    prepare  evidence for every question                      (local GPU, no API)
    answer   production QA over that evidence                 (the production LLM)
    judge    an independent model splits each answer into claims and checks them
             against the cited evidence                       (judge LLM)
    report   rates, catch rate / precision of the checks, manual-audit sheet

    python -m evaluation.answer_verification.measure prepare
    python -m evaluation.answer_verification.measure answer --limit 20 [--mock]
    python -m evaluation.answer_verification.measure judge  --limit 20 [--mock]
    python -m evaluation.answer_verification.measure report
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "src" / "backend" / "evaluation" / "results" / "answer_verification"
EVIDENCE = OUT / "evidence.jsonl"
SAMPLE_SEED = 13


# ----------------------------------------------------------------------------- io


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _env_value(name: str) -> str | None:
    """Read one key from the repo .env without loading the rest into the process."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def sample_order(evidence: list[dict]) -> list[dict]:
    """A fixed random order, so `--limit N` is always the same random N questions."""
    rows = sorted(evidence, key=lambda r: r["qid"])
    random.Random(SAMPLE_SEED).shuffle(rows)
    return rows


# ------------------------------------------------------------------------ prepare


def _chunk_id(paper_id: str, key: str) -> str:
    h = hashlib.sha1(f"{paper_id}:{key}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def prepare(split: str = "test") -> None:
    """Production-faithful evidence for every question (mirrors retrieve() exactly)."""
    from app.ingestion.surrounding import count_tokens
    from app.rag.retrieval import _assign_citation_labels

    from evaluation.chunking_bench.chunkers import section_of
    from evaluation.chunking_bench.run import Runner, build_units

    runner = Runner(split, None)
    units = build_units("prod_s2b", split, runner.papers)
    ranks = runner.ranking("prod_s2b", units, "hybrid:bge-small")
    top_k, budget = 6, 4000
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    with EVIDENCE.open("w") as fh:
        for q in runner.questions:
            paper = runner.by_paper[q.paper_id]
            out: dict[str, dict] = {}
            used = 0
            for ui in ranks[q.qid]:
                u = units[q.paper_id][ui]
                unit_id = _chunk_id(q.paper_id, u.group or f"c{ui}")
                if unit_id in out:
                    continue
                if len(out) >= top_k:
                    continue
                a, b = u.spans[0]
                content = paper.doc[a:b]
                tokens = count_tokens(content)
                if out and used + tokens > budget:
                    continue
                used += tokens
                out[unit_id] = {
                    "chunk_id": unit_id,
                    "paper_id": q.paper_id,
                    "content": content,
                    "matched_text": u.search_text,
                    "chunk_type": "text",
                    "section_path": list(section_of(paper, a)),
                    "metadata": {"chunk_id": unit_id},
                    "parent_chunk_id": unit_id,
                    "sources": ["langchain_bm25_pgvector_ensemble"],
                    "page_start": None,
                    "page_end": None,
                    "_span": [a, b],
                }
            results = list(out.values())
            for rank, item in enumerate(results, 1):
                item["score"] = 1.0 / rank
            _assign_citation_labels(results)
            # Share of the best annotator's gold evidence that made it into the context.
            covered = []
            for spans in q.gold:
                gold = sum(e - s for s, e in spans)
                inter = sum(
                    max(0, min(e, item["_span"][1]) - max(s, item["_span"][0]))
                    for s, e in spans for item in results
                )
                covered.append(inter / gold if gold else 0.0)
            fh.write(json.dumps({
                "qid": q.qid, "paper_id": q.paper_id, "question": q.question,
                "results": results, "evidence_tokens": used,
                "gold_in_context": round(max(covered or [0.0]), 4),
            }, ensure_ascii=False) + "\n")
    print(f"prepared {len(runner.questions)} questions -> {EVIDENCE}")


# ------------------------------------------------------------------------- answer


class _Usage:
    """Collects token usage from the production LLM call via its callback hook."""

    def __init__(self) -> None:
        from langchain_core.callbacks import BaseCallbackHandler

        outer = self
        self.prompt = self.completion = 0

        class Handler(BaseCallbackHandler):
            def on_llm_end(self, response, **kwargs):  # noqa: ANN001
                usage = (response.llm_output or {}).get("token_usage") or {}
                outer.prompt += int(usage.get("prompt_tokens") or 0)
                outer.completion += int(usage.get("completion_tokens") or 0)

        self.handler = Handler()


def _mock_synthesis(question: str, evidence: list) -> Any:
    """Deterministic stand-in for the LLM that exercises every check (exact, repaired and
    invented labels, a supported and an unsupported number)."""
    from app.rag.qa import GroundedSynthesis

    first = evidence[0]
    sentence = re.split(r"(?<=[.!?])\s+", first.text.strip())[0][:200]
    short_id = first.citation.split("#")[-1]  # "ab12]"
    labels = [first.citation, f"#{short_id}", "[Page 99, Section Invented #zzzz]"]
    return GroundedSynthesis(
        answer=f"{sentence} {first.citation} It uses 4242 layers.",
        confidence="high",
        used_citation_labels=labels,
        limitations=[],
    )


class _Transient(Exception):
    pass


def _constrained_schema(qa, labels: list[str]):
    """GroundedSynthesis whose citation labels are an enum of this question's labels.

    With a JSON-schema-constrained backend (Ollama/llama.cpp grammar, vLLM xgrammar), the
    model cannot emit a label outside the list: decoding masks every other token.
    """
    from typing import Literal

    from pydantic import Field, create_model

    return create_model(
        "GroundedSynthesis", __base__=qa.GroundedSynthesis,
        used_citation_labels=(list[Literal[tuple(labels)]], Field(default_factory=list)),
    )


def answer(limit: int | None, model: str, base_url: str, key_env: str, mock: bool,
           min_interval: float, out_name: str, constrained: bool = False) -> None:
    import app.rag.qa as qa
    from app.config import Settings

    evidence = {r["qid"]: r for r in _read_jsonl(EVIDENCE)}
    if not evidence:
        raise SystemExit("run `prepare` first")
    out_path = OUT / out_name
    done = {r["qid"] for r in _read_jsonl(out_path)}
    todo = [r for r in sample_order(list(evidence.values())) if r["qid"] not in done]
    if limit is not None:
        todo = todo[: max(0, limit - len(done))]
    key = _env_value(key_env) if not mock else "mock"
    if not key:
        raise SystemExit(f"{key_env} is not set")
    cfg = Settings(
        _env_file=None,
        llm_enabled=True, allow_external_api=True, llm_provider="openai",
        llm_model=model, llm_api_key=key, llm_base_url=base_url,
        llm_max_retries=0, llm_timeout_seconds=180, qa_query_rewrite=False,
        metrics_enabled=False, langsmith_tracing=False,
    )

    current: dict[str, Any] = {}
    qa.retrieve = lambda query, **kw: {  # evidence fixed per question
        "query": query, "results": current["row"]["results"],
        "diagnostics": {"retriever": "offline_replica", "returned": len(current["row"]["results"])},
    }
    usage = _Usage()
    qa.llm_callbacks = lambda: [usage.handler]
    original = qa._llm_synthesize

    def recording_synthesize(*, question, evidence, settings, standalone_query=None):
        if mock:
            syn = _mock_synthesis(question, evidence)
        else:
            base_schema = qa.GroundedSynthesis
            if constrained:
                qa.GroundedSynthesis = _constrained_schema(
                    qa, [item["citation"] for item in current["row"]["results"]])
            try:
                syn = original(question=question, evidence=evidence, settings=settings,
                               standalone_query=standalone_query)
            except Exception as exc:
                # Provider trouble is not a verification event: retry the question later.
                name = type(exc).__name__
                if any(k in name for k in ("RateLimit", "APIConnection", "APITimeout",
                                           "InternalServer", "APIStatus", "ServiceUnavailable")):
                    raise _Transient(f"{name}: {exc}") from exc
                current["synth_error"] = f"{name}: {str(exc)[:300]}"
                raise
            finally:
                qa.GroundedSynthesis = base_schema
        current["raw"] = syn.model_dump()
        return syn

    qa._llm_synthesize = recording_synthesize

    print(f"answering {len(todo)} questions with {model} (done before: {len(done)})", flush=True)
    for n, row in enumerate(todo, 1):
        for attempt in range(6):
            current.clear()
            current["row"] = row
            usage.prompt = usage.completion = 0
            started = time.time()
            try:
                result, _state = qa.answer_paper_question(
                    paper_id=row["paper_id"], question=row["question"], settings=cfg, top_k=6
                )
            except _Transient as exc:
                wait = min(300, 20 * 2 ** attempt)
                print(f"  transient ({exc}); retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            # answer_paper_question swallows exceptions into the extractive fallback;
            # a transient one must not be recorded as a verification event.
            fallback = result.diagnostics.get("llm_fallback")
            if fallback == "_Transient":
                wait = min(300, 20 * 2 ** attempt)
                print(f"  transient provider error; retry in {wait}s", flush=True)
                time.sleep(wait)
                continue
            break
        else:
            print(f"  giving up on {row['qid']} after repeated provider errors", flush=True)
            continue
        allowed = {item["citation"]: item for item in row["results"]}
        raw = current.get("raw") or {}
        label_audit = []
        for raw_label in raw.get("used_citation_labels") or []:
            resolved = qa.resolve_citation_label(raw_label, allowed)
            kind = "exact" if raw_label.strip() in allowed else ("repaired" if resolved else "dropped")
            label_audit.append({"raw": raw_label, "resolved": resolved, "kind": kind})
        record = {
            "qid": row["qid"], "paper_id": row["paper_id"], "question": row["question"],
            "model": "mock" if mock else model,
            "evidence_labels": list(allowed),
            "gold_in_context": row["gold_in_context"],
            "raw": raw,
            "synth_error": current.get("synth_error"),
            "labels": label_audit,
            "final": {
                "answer": result.answer, "confidence": result.confidence, "mode": result.mode,
                "citations": [c.label for c in result.citations],
                "limitations": result.limitations,
                "unsupported_numbers": result.diagnostics.get("unsupported_numbers") or [],
                "llm_fallback": result.diagnostics.get("llm_fallback"),
            },
            "usage": {"prompt_tokens": usage.prompt, "completion_tokens": usage.completion},
            "seconds": round(time.time() - started, 2),
        }
        _append_jsonl(out_path, record)
        f = record["final"]
        print(f"[{len(done) + n}] {row['qid'][:10]} mode={f['mode']:26s} conf={f['confidence']:12s} "
              f"labels={[l['kind'] for l in label_audit]} nums={f['unsupported_numbers']} "
              f"{record['seconds']}s", flush=True)
        if min_interval:
            time.sleep(max(0.0, min_interval - (time.time() - started)))


# -------------------------------------------------------------------------- judge

JUDGE_SYSTEM = (
    "You are a strict fact-checker for answers about research papers. You are given a "
    "question, an answer written by another model, and the evidence passages the answer "
    "cited. Split the answer into atomic factual claims about the paper (skip greetings, "
    "hedges and statements that only say information is missing). Judge every claim using "
    "ONLY the given evidence, never your own knowledge:\n"
    "- supported: the evidence states it or it follows directly;\n"
    "- partial: part is supported, part is not, or the claim overstates the evidence;\n"
    "- unsupported: the evidence does not state it, or contradicts it.\n"
    "Set contradicted=true only when the evidence says something incompatible. For every "
    "number in a claim (counts, scores, sizes, years), say whether the evidence supports "
    "that number in that role. Reply with JSON only, in this shape: "
    '{"claims": [{"claim": "...", "verdict": "supported|partial|unsupported", '
    '"contradicted": false, "numbers": [{"value": "...", "supported": true}], '
    '"reason": "..."}]}'
)


def _judge_messages(rec: dict, evidence_by_label: dict[str, str]) -> list[dict]:
    cited = rec["final"]["citations"]
    blocks = "\n\n".join(f"{label}\n{evidence_by_label[label]}" for label in cited if label in evidence_by_label)
    user = (f"Question:\n{rec['question']}\n\nAnswer:\n{rec['final']['answer']}\n\n"
            f"Cited evidence:\n{blocks}")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _mock_judge(rec: dict) -> dict:
    claims = [{"claim": "first sentence", "verdict": "supported", "contradicted": False,
               "numbers": [], "reason": "mock"}]
    if "4242" in rec["final"]["answer"]:
        claims.append({"claim": "It uses 4242 layers.", "verdict": "unsupported",
                       "contradicted": False, "numbers": [{"value": "4242", "supported": False}],
                       "reason": "mock"})
    return {"claims": claims}


def judge(limit: int | None, model: str, base_url: str, key_env: str, mock: bool,
          answers_name: str, min_interval: float) -> None:
    from openai import OpenAI

    evidence = {r["qid"]: r for r in _read_jsonl(EVIDENCE)}
    answers = _read_jsonl(OUT / answers_name)
    out_path = OUT / f"judged_{answers_name}"
    done = {r["qid"] for r in _read_jsonl(out_path)}
    targets = [r for r in answers
               if r["final"]["mode"] == "langchain_openai_grounded"
               and r["final"]["confidence"] != "insufficient" and r["qid"] not in done]
    if limit is not None:
        targets = targets[: max(0, limit - len(done))]
    client = None if mock else OpenAI(api_key=_env_value(key_env), base_url=base_url, max_retries=4)
    print(f"judging {len(targets)} answers with {'mock' if mock else model}", flush=True)
    for n, rec in enumerate(targets, 1):
        started = time.time()
        ev = {item["citation"]: item["content"] for item in evidence[rec["qid"]]["results"]}
        usage = {}
        if mock:
            verdict = _mock_judge(rec)
        else:
            resp = client.chat.completions.create(
                model=model, messages=_judge_messages(rec, ev), temperature=0,
                response_format={"type": "json_object"}, timeout=180,
            )
            text = resp.choices[0].message.content or "{}"
            try:
                verdict = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", text, re.S)
                verdict = json.loads(m.group(0)) if m else {"claims": [], "parse_error": text[:500]}
            if resp.usage:
                usage = {"prompt_tokens": resp.usage.prompt_tokens,
                         "completion_tokens": resp.usage.completion_tokens}
        _append_jsonl(out_path, {"qid": rec["qid"], "judge_model": "mock" if mock else model,
                                 "verdict": verdict, "usage": usage})
        bad = sum(c.get("verdict") != "supported" for c in verdict.get("claims", []))
        print(f"[{len(done) + n}] {rec['qid'][:10]} claims={len(verdict.get('claims', []))} "
              f"not_supported={bad}", flush=True)
        if min_interval:
            time.sleep(max(0.0, min_interval - (time.time() - started)))


# ------------------------------------------------------------------------- report


def _pct(a: float, b: float) -> str:
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"


def _ci(k: int, n: int) -> str:
    """Wilson 95% interval for a proportion."""
    if not n:
        return ""
    import math

    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"[{100 * max(0, centre - half):.1f}%, {100 * min(1, centre + half):.1f}%]"


def report(answers_name: str) -> str:
    answers = _read_jsonl(OUT / answers_name)
    judged = {r["qid"]: r for r in _read_jsonl(OUT / f"judged_{answers_name}")}
    n = len(answers)
    if not n:
        return "no answers yet"
    modes = [r["final"]["mode"] for r in answers]
    llm = [r for r in answers if r["final"]["mode"] == "langchain_openai_grounded"]
    fallback = [r for r in answers if r["final"]["llm_fallback"]]
    no_cite = [r for r in fallback if r["final"]["llm_fallback"] == "ValueError"]
    insufficient = [r for r in llm if r["final"]["confidence"] == "insufficient"]
    answered = [r for r in llm if r["final"]["confidence"] != "insufficient"]
    labels = [l for r in answers for l in r["labels"]]
    lk = {k: sum(l["kind"] == k for l in labels) for k in ("exact", "repaired", "dropped")}
    ans_dropped = sum(any(l["kind"] == "dropped" for l in r["labels"]) for r in answers)
    ans_repaired = sum(any(l["kind"] == "repaired" for l in r["labels"]) for r in answers)
    num_flag = [r for r in answered if r["final"]["unsupported_numbers"]]
    insuff_with_gold = [r for r in insufficient if r["gold_in_context"] >= 0.5]
    tok_in = sum(r["usage"]["prompt_tokens"] for r in answers)
    tok_out = sum(r["usage"]["completion_tokens"] for r in answers)

    lines = [
        f"# Answer verification: offline measurement ({n} questions, model: {answers[0]['model']})",
        "",
        "## How often each check fires",
        "| Event | Count | 95% CI |",
        "|---|---|---|",
        f"| LLM answer reached the user (`langchain_openai_grounded`) | {_pct(len(llm), n)} | {_ci(len(llm), n)} |",
        f"| Fallback to extractive, any reason | {_pct(len(fallback), n)} | {_ci(len(fallback), n)} |",
        f"| ... because no cited label was valid (verification rejected the answer) | {_pct(len(no_cite), n)} | {_ci(len(no_cite), n)} |",
        f"| LLM said `insufficient` | {_pct(len(insufficient), n)} | {_ci(len(insufficient), n)} |",
        f"| ... although at least half of the gold evidence was in its context | {_pct(len(insuff_with_gold), len(insufficient))} | {_ci(len(insuff_with_gold), len(insufficient))} |",
        f"| Answer had a repaired (loosely copied) label | {_pct(ans_repaired, n)} | {_ci(ans_repaired, n)} |",
        f"| Answer had a dropped (unresolvable) label | {_pct(ans_dropped, n)} | {_ci(ans_dropped, n)} |",
        f"| Answered: number check lowered confidence | {_pct(len(num_flag), len(answered))} | {_ci(len(num_flag), len(answered))} |",
        "",
        f"Labels the model wrote: {sum(lk.values())} (exact {lk['exact']}, repaired {lk['repaired']}, dropped {lk['dropped']})",
        f"Answer modes: {dict((m, modes.count(m)) for m in set(modes))}",
        f"Answering tokens: {tok_in} in / {tok_out} out "
        f"(mean {tok_in / n:.0f} / {tok_out / n:.0f} per question)",
    ]

    js = [(r, judged[r["qid"]]["verdict"]) for r in answered if r["qid"] in judged]
    if js:
        claims = [(r, c) for r, v in js for c in v.get("claims", [])]
        verdicts = [c.get("verdict") for _, c in claims]
        bad_ans = [(r, v) for r, v in js if any(c.get("verdict") != "supported" for c in v.get("claims", []))]
        unsup_ans = [(r, v) for r, v in js if any(c.get("verdict") == "unsupported" for c in v.get("claims", []))]
        # Warned by the checks (number check) vs low confidence from any source.
        caught = [r for r, _ in unsup_ans if r["final"]["unsupported_numbers"]]
        warned_any = [r for r, _ in unsup_ans if r["final"]["confidence"] == "low"]
        num_bad_ans = [(r, v) for r, v in js
                       if any(not x.get("supported", True) for c in v.get("claims", []) for x in c.get("numbers", []))]
        num_caught = [r for r, _ in num_bad_ans if r["final"]["unsupported_numbers"]]
        flagged_js = [(r, v) for r, v in js if r["final"]["unsupported_numbers"]]
        flag_true = [r for r, v in flagged_js
                     if any(not x.get("supported", True) for c in v.get("claims", []) for x in c.get("numbers", []))]
        lines += [
            "",
            f"## Independent judge ({js[0][1] and judged[js[0][0]['qid']]['judge_model']}) on {len(js)} answered questions",
            "| Measure | Value | 95% CI |",
            "|---|---|---|",
            f"| Claims judged | {len(claims)} | |",
            f"| Claims `unsupported` | {_pct(verdicts.count('unsupported'), len(claims))} | {_ci(verdicts.count('unsupported'), len(claims))} |",
            f"| Claims `partial` | {_pct(verdicts.count('partial'), len(claims))} | {_ci(verdicts.count('partial'), len(claims))} |",
            f"| Claims contradicted by the evidence | {_pct(sum(bool(c.get('contradicted')) for _, c in claims), len(claims))} | |",
            f"| Answers with at least one claim not fully supported | {_pct(len(bad_ans), len(js))} | {_ci(len(bad_ans), len(js))} |",
            f"| Answers with at least one `unsupported` claim | {_pct(len(unsup_ans), len(js))} | {_ci(len(unsup_ans), len(js))} |",
            f"| **Catch rate**: of those, answers the number check flagged | {_pct(len(caught), len(unsup_ans))} | {_ci(len(caught), len(unsup_ans))} |",
            f"| ... answers shown with `low` confidence for any reason (model or check) | {_pct(len(warned_any), len(unsup_ans))} | {_ci(len(warned_any), len(unsup_ans))} |",
            f"| Number check recall: answers with a judged-unsupported number that were flagged | {_pct(len(num_caught), len(num_bad_ans))} | {_ci(len(num_caught), len(num_bad_ans))} |",
            f"| Number check precision: flagged answers where the judge also found a bad number | {_pct(len(flag_true), len(flagged_js))} | {_ci(len(flag_true), len(flagged_js))} |",
        ]
        # Manual audit sheet: random claims, to check the judge itself.
        rng = random.Random(7)
        audit = rng.sample(claims, min(40, len(claims)))
        ev = {r["qid"]: r for r in _read_jsonl(EVIDENCE)}
        sheet = OUT / f"audit_{answers_name.replace('.jsonl', '')}.csv"
        with sheet.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["qid", "question", "claim", "judge_verdict", "judge_reason",
                        "cited_evidence", "YOUR_VERDICT (supported/partial/unsupported)"])
            for r, c in audit:
                cited = "\n\n".join(f"{it['citation']}\n{it['content']}" for it in ev[r["qid"]]["results"]
                                    if it["citation"] in r["final"]["citations"])
                w.writerow([r["qid"], r["question"], c.get("claim"), c.get("verdict"), c.get("reason"),
                            cited, ""])
        lines += ["", f"Manual audit sheet (40 random claims, to check the judge): {sheet}"]
    text = "\n".join(lines)
    (OUT / f"report_{answers_name.replace('.jsonl', '')}.md").write_text(text + "\n")
    return text


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for name in ("answer", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--mock", action="store_true")
        p.add_argument("--model", default="nvidia/nemotron-3.5-super-vl:free")
        p.add_argument("--base-url", default="https://openrouter.ai/api/v1")
        p.add_argument("--key-env", default="OPENROUTER_API_KEY")
        p.add_argument("--min-interval", type=float, default=0.0,
                       help="seconds between requests (free tiers allow ~20/minute)")
        p.add_argument("--answers", default="answers.jsonl")
    sub.choices["answer"].add_argument(
        "--constrained", action="store_true",
        help="restrict used_citation_labels to an enum of the evidence labels")
    r = sub.add_parser("report")
    r.add_argument("--answers", default="answers.jsonl")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "answer":
        answer(a.limit, a.model, a.base_url, a.key_env, a.mock, a.min_interval, a.answers,
               a.constrained)
    elif a.cmd == "judge":
        judge(a.limit, a.model, a.base_url, a.key_env, a.mock, a.answers, a.min_interval)
    else:
        print(report(a.answers))


if __name__ == "__main__":
    main()
