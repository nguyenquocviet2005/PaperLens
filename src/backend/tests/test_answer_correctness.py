"""Scoring helpers of the answer-correctness evaluation (no model or dataset needed)."""

from evaluation.answer_correctness import _VERDICT_RE, answer_f1, strip_labels, token_f1


def test_citation_labels_do_not_count_as_answer_tokens():
    text = "They train on Quora Question Pairs [Section 4 Data #9f3a]. #b05b"
    assert strip_labels(text) == "They train on Quora Question Pairs ."


def test_token_f1_uses_squad_normalization_and_best_annotator():
    assert token_f1("The Quora dataset.", "quora dataset") == 1.0
    assert token_f1("CNN", "RNN") == 0.0
    refs = [{"type": "extractive", "text": "RNN"}, {"type": "extractive", "text": "CNN, RNN"}]
    assert answer_f1("CNN and RNN", refs) == token_f1("CNN and RNN", "CNN, RNN")


def test_last_verdict_line_wins():
    raw = "It says VERDICT: correct is not enough.\nVERDICT: **partial**"
    assert _VERDICT_RE.findall(raw)[-1].lower() == "partial"
