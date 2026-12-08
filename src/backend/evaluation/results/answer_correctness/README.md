# Answer correctness on QASPER (2026-12-08)

How often the grounded-QA answer is right, judged against QASPER's gold answers.
`answer_verification/` checks that answers are supported by their citations. This
checks whether they are correct. The script is
[`evaluation/answer_correctness.py`](../../answer_correctness.py).

## Setup

- **Questions:** 137 QASPER test questions, a fixed random sample (seed 13). Every one has
  gold evidence that can be located in the paper.
- **Answers:** produced by the production QA code (`app.rag.qa.answer_paper_question`)
  with Qwen3-8B (Q4, Ollama) over production-style retrieval: small-to-big chunks,
  BM25 + bge-small RRF, top 6. They come from `answer_verification/answers_*.jsonl`.
- **Answer F1:** QASPER's official token F1, max over annotators, after citation labels
  are stripped. It heavily penalizes long but correct answers. For example, "Yes, they
  compare..." scores low against "Yes".
- **Judge:** a local Qwen3-8B (`qwen3-8b-local`, temperature 0). It sees the question,
  every annotator's answer and the app's answer, and returns correct (1), partial (0.5)
  or incorrect (0). Abstentions ("insufficient evidence") count as incorrect, because
  every question in the sample is answerable.
- **CIs:** 95% bootstrap over questions.

## Results

| Run | n | Judge score | 95% CI | correct / partial / incorrect | Abstained | Answer F1 |
|---|---|---|---|---|---|---|
| Constrained citation labels | 137 | **0.75** | 0.69–0.81 | 90 / 26 / 21 | 4 | 0.26 |
| Free-text labels | 131 | 0.64 | 0.57–0.72 | 75 / 18 / 38 | 7 | 0.21 |

**Paired comparison, same 131 questions.** Constrained decoding raises the judge score
from 0.64 to 0.75. The difference is +0.11 (95% CI +0.03 to +0.18), with 31 wins, 13
losses and 87 ties.

Most of the gain comes from fewer fallbacks. Without constraints, 24 answers fell back to
the extractive answer because their citation labels were invalid. On those 24 questions,
constrained answers score 0.67 against 0.25. On questions where both runs used the LLM,
the scores are close: 0.77 vs 0.73.

### Retrieval vs generation (constrained run)

| Gold evidence in context (≥ 50%) | n | Judge score |
|---|---|---|
| yes | 125 | 0.79 |
| no | 12 | 0.38 |

When retrieval misses, the answer is usually wrong. Retrieval finds the gold evidence for
91% of the questions, so most of the remaining errors happen in generation.

### By gold answer type (constrained run)

| Type | n | Judge score |
|---|---|---|
| extractive | 75 | 0.82 |
| yes/no | 17 | 0.82 |
| abstractive | 38 | 0.62 |
| unanswerable (majority of annotators) | 7 | 0.57 |

## How far to trust the judge

The judge is the same model family as the generator, so it may favour its own answers.
To check it, 30 answers from the constrained run were relabelled blind to the judge's
verdict, by Claude (the assistant that built this evaluation), not by a human expert.
The sample is in `audit_answers_qwen3-8b_constrained.jsonl`.

- **Agreement:** 23 / 30 (77%) exact, and also 23 / 30 on correct vs not correct.
- **Where they disagreed:** every disagreement was between correct and partial. The
  judge was the stricter one in 5 of the 7. They never disagreed on incorrect.
- **Effect on the score:** on this sample the judge scores 0.80 and the relabel scores
  0.85. The judge score is therefore, if anything, slightly conservative.

A second annotator, or a judge from a different model family, would make the absolute
number firmer. The paired comparison between runs does not depend on that, because both
runs use the same judge.

## Reproduce

```bash
cd src/backend
# needs Ollama with qwen3-8b-local and runtime/data/qasper/qasper-test-v0.3.json
python -m evaluation.answer_correctness judge  --answers answers_qwen3-8b_constrained.jsonl answers_qwen3-8b.jsonl
python -m evaluation.answer_correctness report --answers answers_qwen3-8b_constrained.jsonl answers_qwen3-8b.jsonl
python -m evaluation.answer_correctness agreement
```

Judging takes 1 to 3 s per answer on an 8 GB laptop GPU. Verdicts are cached in
`judge_cache.jsonl`, keyed by model, question and answer text.
