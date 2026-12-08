"""Is the grounded-QA answer actually correct? Scored against QASPER's gold answers.

answer_verification/ measures whether answers are *supported by their citations*; this
measures whether they are *right*. It reuses the answers that stage produced with the
production QA code (answers_*.jsonl), so nothing is regenerated here.

Two scores per answer, both local (no paid API):
  * answer F1: QASPER's official token F1 (SQuAD normalization, max over annotators),
    after citation labels are stripped. Strict for long free-form answers, so it
    under-rates correct but verbose replies; reported because it is the standard metric.
  * judge: a local LLM (Ollama, default qwen3-8b-local) compares the answer with every
    annotator's gold answer and returns correct / partial / incorrect. Scored 1 / 0.5 / 0.

Results are split by gold_in_context (did retrieval put the gold evidence in front of
the model?), so a wrong answer can be blamed on retrieval or on generation.

    python -m evaluation.answer_correctness judge  --answers answers_qwen3-8b_constrained.jsonl
    python -m evaluation.answer_correctness report --answers answers_qwen3-8b_constrained.jsonl [...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QASPER = ROOT / "runtime" / "data" / "qasper"
AV_DIR = ROOT / "src" / "backend" / "evaluation" / "results" / "answer_verification"
OUT = ROOT / "src" / "backend" / "evaluation" / "results" / "answer_correctness"
VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

_LABEL_RE = re.compile(r"\[[^\[\]]*#[0-9a-f]{4,36}\]|#[0-9a-f]{4,36}\b", re.I)


# --------------------------------------------------------------------------- gold


def load_gold(split: str = "test") -> dict[str, list[dict]]:
    """qid -> one entry per annotator: {"type", "text"}, as in the QASPER evaluator."""
    raw = json.loads((QASPER / f"qasper-{split}-v0.3.json").read_text(encoding="utf-8"))
    gold: dict[str, list[dict]] = {}
    for entry in raw.values():
        for qa in entry.get("qas") or []:
            refs = []
            for ans in qa.get("answers") or []:
                a = ans.get("answer") or {}
                if a.get("unanswerable"):
                    refs.append({"type": "none", "text": "Unanswerable"})
                elif a.get("extractive_spans"):
                    refs.append({"type": "extractive", "text": ", ".join(a["extractive_spans"])})
                elif a.get("free_form_answer"):
                    refs.append({"type": "abstractive", "text": a["free_form_answer"]})
                elif a.get("yes_no") is not None:
                    refs.append({"type": "boolean", "text": "Yes" if a["yes_no"] else "No"})
            gold[qa["question_id"]] = refs
    return gold


# ---------------------------------------------------------------------- answer F1


def strip_labels(text: str) -> str:
    return re.sub(r"\s+", " ", _LABEL_RE.sub(" ", text or "")).strip()


def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _normalize(prediction).split(), _normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def answer_f1(prediction: str, refs: list[dict]) -> float:
    return max((token_f1(prediction, r["text"]) for r in refs), default=0.0)


# -------------------------------------------------------------------------- judge

JUDGE_PROMPT = """You grade answers to questions about a scientific paper.

Question: {question}

Reference answers written by {n} annotators who read the whole paper (they may disagree;
an answer that matches ANY of them counts):
{refs}

Answer to grade:
{answer}

Decide whether the answer to grade gives the same information as a reference answer.
- correct: it states what a reference states (paraphrase is fine; extra detail is fine
  unless it contradicts the reference).
- partial: it gets part of a reference right but misses or garbles a key part.
- incorrect: it is wrong, contradicts every reference, answers a different question, or
  says the paper does not contain the answer.
Yes/no references: the answer must take the same side.

Reply with one short sentence of reasoning, then a last line exactly of the form
VERDICT: correct|partial|incorrect"""

_VERDICT_RE = re.compile(r"VERDICT:\s*\**\s*(correct|partial|incorrect)", re.I)


def _chat(prompt: str, *, model: str, base_url: str) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 300, "num_ctx": 8192},
    }).encode()
    req = urllib.request.Request(f"{base_url}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["message"]["content"]


def judge_one(question: str, answer: str, refs: list[dict], *, model: str, base_url: str) -> dict:
    ref_lines = "\n".join(f"{i + 1}. ({r['type']}) {r['text']}" for i, r in enumerate(refs))
    prompt = JUDGE_PROMPT.format(question=question, n=len(refs), refs=ref_lines, answer=answer)
    raw = _chat(prompt, model=model, base_url=base_url)
    raw = re.sub(r"(?s)<think>.*?</think>", "", raw).strip()
    found = _VERDICT_RE.findall(raw)
    return {"verdict": found[-1].lower() if found else None, "judge_raw": raw}


def _cache_key(qid: str, answer: str, model: str) -> str:
    return hashlib.sha1(f"{model}\0{qid}\0{answer}".encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _answer_text(row: dict) -> tuple[str, bool]:
    """Final answer shown to the user, and whether the app abstained."""
    final = row.get("final") or {}
    text = strip_labels(final.get("answer") or "")
    abstained = final.get("confidence") == "insufficient" or not text
    return text, abstained


def run_judge(answers_file: str, *, model: str, base_url: str, limit: int | None) -> None:
    gold = load_gold()
    rows = _read_jsonl(AV_DIR / answers_file)[: limit or None]
    cache_path = OUT / "judge_cache.jsonl"
    cache = {r["key"]: r for r in _read_jsonl(cache_path)}
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    for row in rows:
        refs = gold.get(row["qid"]) or []
        text, abstained = _answer_text(row)
        if abstained or not refs:
            continue
        key = _cache_key(row["qid"], text, model)
        if key in cache:
            continue
        t0 = time.time()
        result = judge_one(row["question"], text, refs, model=model, base_url=base_url)
        entry = {"key": key, "qid": row["qid"], "model": model, **result,
                 "seconds": round(time.time() - t0, 2)}
        cache[key] = entry
        with cache_path.open("a") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        done += 1
        print(f"[{done}] {row['qid'][:8]} {entry['verdict']} ({entry['seconds']}s)", flush=True)
    print(f"judged {done} new answers; cache has {len(cache)}")


# ------------------------------------------------------------------------- report


def _bootstrap(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def score_rows(answers_file: str, model: str) -> list[dict]:
    gold = load_gold()
    cache = {r["key"]: r for r in _read_jsonl(OUT / "judge_cache.jsonl")}
    scored = []
    for row in _read_jsonl(AV_DIR / answers_file):
        refs = gold.get(row["qid"]) or []
        if not refs:
            continue
        text, abstained = _answer_text(row)
        judged = None if abstained else cache.get(_cache_key(row["qid"], text, model))
        verdict = "incorrect" if abstained else (judged or {}).get("verdict")
        answerable = any(r["type"] != "none" for r in refs)
        scored.append({
            "qid": row["qid"],
            "question": row["question"],
            "answer": text,
            "refs": refs,
            "abstained": abstained,
            "answerable": answerable,
            "gold_in_context": row.get("gold_in_context"),
            "f1": 0.0 if abstained else answer_f1(text, refs),
            "verdict": verdict,
            "judge": VERDICT_SCORE.get(verdict) if verdict else None,
            "majority_type": Counter(r["type"] for r in refs).most_common(1)[0][0],
        })
    return scored


def _summary(rows: list[dict]) -> dict:
    judged = [r["judge"] for r in rows if r["judge"] is not None]
    f1 = [r["f1"] for r in rows]
    verdicts = Counter(r["verdict"] or "unjudged" for r in rows)
    return {
        "n": len(rows),
        "answer_f1": round(sum(f1) / len(f1), 3) if f1 else None,
        "answer_f1_ci": [round(x, 3) for x in _bootstrap(f1)],
        "judge_score": round(sum(judged) / len(judged), 3) if judged else None,
        "judge_ci": [round(x, 3) for x in _bootstrap(judged)],
        "correct": verdicts["correct"],
        "partial": verdicts["partial"],
        "incorrect": verdicts["incorrect"],
        "abstained": sum(r["abstained"] for r in rows),
        "unjudged": verdicts["unjudged"],
    }


def report(answers_files: list[str], model: str) -> dict:
    out: dict = {"judge_model": model, "runs": {}}
    for name in answers_files:
        rows = score_rows(name, model)
        hit = [r for r in rows if (r["gold_in_context"] or 0) >= 0.5]
        miss = [r for r in rows if (r["gold_in_context"] or 0) < 0.5]
        by_type = {t: _summary([r for r in rows if r["majority_type"] == t])
                   for t in sorted({r["majority_type"] for r in rows})}
        out["runs"][name] = {
            "all": _summary(rows),
            "gold_evidence_retrieved": _summary(hit),
            "gold_evidence_missed": _summary(miss),
            "by_answer_type": by_type,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))
    return out


def audit_sheet(answers_file: str, model: str, n: int, seed: int = 7) -> Path:
    """A blind sample (no judge verdict shown) for checking the judge by hand."""
    rows = [r for r in score_rows(answers_file, model) if not r["abstained"]]
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    path = OUT / f"audit_{Path(answers_file).stem}.jsonl"
    with path.open("w") as fh:
        for r in sample:
            fh.write(json.dumps({"qid": r["qid"], "question": r["question"], "refs": r["refs"],
                                 "answer": r["answer"], "human": None}, ensure_ascii=False) + "\n")
    return path


def judge_agreement(answers_file: str, model: str) -> dict:
    path = OUT / f"audit_{Path(answers_file).stem}.jsonl"
    labels = {r["qid"]: r["human"] for r in _read_jsonl(path) if r.get("human")}
    judged = {r["qid"]: r["verdict"] for r in score_rows(answers_file, model)}
    pairs = [(labels[q], judged.get(q)) for q in labels]
    exact = sum(h == j for h, j in pairs)
    # Collapse to correct vs not, the decision that matters for a pass rate.
    binary = sum((h == "correct") == (j == "correct") for h, j in pairs)
    return {"n": len(pairs), "exact_agreement": exact, "binary_agreement": binary,
            "confusion": Counter(f"human={h} judge={j}" for h, j in pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["judge", "report", "audit", "agreement"])
    parser.add_argument("--answers", nargs="+", default=["answers_qwen3-8b_constrained.jsonl"])
    parser.add_argument("--model", default="qwen3-8b-local")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()
    if args.stage == "judge":
        for name in args.answers:
            run_judge(name, model=args.model, base_url=args.base_url, limit=args.limit)
    elif args.stage == "report":
        print(json.dumps(report(args.answers, args.model), indent=2))
    elif args.stage == "audit":
        print(audit_sheet(args.answers[0], args.model, args.n))
    else:
        print(json.dumps(judge_agreement(args.answers[0], args.model), indent=2, default=dict))


if __name__ == "__main__":
    main()
