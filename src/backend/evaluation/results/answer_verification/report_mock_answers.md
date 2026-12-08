# Answer verification: offline measurement (20 questions, model: mock)

## How often each check fires
| Event | Count | 95% CI |
|---|---|---|
| LLM answer reached the user (`langchain_openai_grounded`) | 20/20 (100.0%) | [83.9%, 100.0%] |
| Fallback to extractive, any reason | 0/20 (0.0%) | [0.0%, 16.1%] |
| ... because no cited label was valid (verification rejected the answer) | 0/20 (0.0%) | [0.0%, 16.1%] |
| LLM said `insufficient` | 0/20 (0.0%) | [0.0%, 16.1%] |
| ... although at least half of the gold evidence was in its context | 0/0 |  |
| Answer had a repaired (loosely copied) label | 20/20 (100.0%) | [83.9%, 100.0%] |
| Answer had a dropped (unresolvable) label | 20/20 (100.0%) | [83.9%, 100.0%] |
| Answered: number check lowered confidence | 20/20 (100.0%) | [83.9%, 100.0%] |

Labels the model wrote: 60 (exact 20, repaired 20, dropped 20)
Answer modes: {'langchain_openai_grounded': 20}
Answering tokens: 0 in / 0 out (mean 0 / 0 per question)

## Independent judge (mock) on 20 answered questions
| Measure | Value | 95% CI |
|---|---|---|
| Claims judged | 40 | |
| Claims `unsupported` | 20/40 (50.0%) | [35.2%, 64.8%] |
| Claims `partial` | 0/40 (0.0%) | [0.0%, 8.8%] |
| Claims contradicted by the evidence | 0/40 (0.0%) | |
| Answers with at least one claim not fully supported | 20/20 (100.0%) | [83.9%, 100.0%] |
| Answers with at least one `unsupported` claim | 20/20 (100.0%) | [83.9%, 100.0%] |
| **Catch rate**: of those, answers the number check flagged | 20/20 (100.0%) | [83.9%, 100.0%] |
| ... answers shown with `low` confidence for any reason (model or check) | 20/20 (100.0%) | [83.9%, 100.0%] |
| Number check recall: answers with a judged-unsupported number that were flagged | 20/20 (100.0%) | [83.9%, 100.0%] |
| Number check precision: flagged answers where the judge also found a bad number | 20/20 (100.0%) | [83.9%, 100.0%] |

Manual audit sheet (40 random claims, to check the judge): /home/viet2005/workspace/Research/PaperLens/src/backend/evaluation/results/answer_verification/audit_mock_answers.csv
