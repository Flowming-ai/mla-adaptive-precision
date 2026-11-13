"""LongBench metric re-implementations against hand-computed values and the reference rules."""

from __future__ import annotations

import pytest

from mlakv.data.longbench import (
    Sample,
    build_input_ids,
    classification_score,
    normalize_answer,
    qa_f1_score,
    retrieval_score,
    score,
    stratified_subset,
)


def test_normalisation():
    assert normalize_answer("The  Quick, brown fox!") == "quick brown fox"
    assert normalize_answer("An apple a day") == "apple day"


def test_qa_f1():
    assert qa_f1_score("Paris", "paris.") == 1.0
    assert qa_f1_score("the city of Paris", "Paris") == pytest.approx(2 * (1 / 3) * 1 / (1 / 3 + 1))
    assert qa_f1_score("London", "Paris") == 0.0
    assert qa_f1_score("", "Paris") == 0.0


def test_retrieval_and_classification():
    assert retrieval_score("Paragraph 12", "Paragraph 12") == 1.0
    assert retrieval_score("It is Paragraph 3 or Paragraph 12", "Paragraph 12") == 0.5
    assert retrieval_score("no idea", "Paragraph 12") == 0.0
    classes = ["Food", "Fast Food", "Animal"]
    assert classification_score("Type: Animal", "Animal", all_classes=classes) == 1.0
    # "Food" is a substring of the true class "Fast Food" and must not count against it
    assert classification_score("Fast Food", "Fast Food", all_classes=classes) == 1.0
    assert classification_score("Food or Animal", "Animal", all_classes=classes) == 0.5
    assert classification_score("Animal", "Food", all_classes=classes) == 0.0


def test_score_takes_best_answer_and_first_line():
    s = Sample("hotpotqa", 0, "p", ["New York", "NYC"], None, 5000)
    assert score(s, "nyc") == 1.0 and s.bucket == "4-8k"
    t = Sample("triviaqa", 0, "p", ["Paris"], None, 100)
    assert score(t, "\nParis\nQuestion: next one ...") == 1.0  # only the first line is scored
    assert score(Sample("hotpotqa", 0, "p", ["Paris"], None, 100), "Paris\nand more words") < 1.0


def test_stratified_subset():
    samples = [Sample("trec", i, "p", ["a"], ["a"], length) for i, length in
               enumerate([100] * 10 + [5000] * 3 + [9000] * 10)]
    subset = stratified_subset(samples, 4, seed=1)
    assert [sum(s.bucket == b for s in subset) for b in ("0-4k", "4-8k", "8k+")] == [4, 3, 4]
    assert subset == stratified_subset(samples, 4, seed=1)  # deterministic


class _Tok:
    """Whitespace tokenizer standing in for the real one."""

    def encode(self, text, add_bos=False):
        ids = [hash(w) % 1000 for w in text.split()]
        self._last = text.split()
        return ([-1] if add_bos else []) + ids

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)


def test_prompt_building_truncates_in_the_middle_and_adds_chat_format():
    tok = _Tok()
    long = Sample("hotpotqa", 0, " ".join(f"t{i}" for i in range(100)), ["x"], None, 100)
    ids = build_input_ids(long, tok, max_prompt_tokens=10)
    # BOS + truncated prompt + "User:" + "Assistant:".  The two decoded halves are
    # concatenated without a separator (as in the reference), which merges the two
    # words at the seam for this whitespace tokenizer: 5 + 5 - 1 = 9 words.
    assert ids[0] == -1 and len(ids) == 1 + 9 + 2
    assert tok._last[0] == "User:" and tok._last[-1] == "Assistant:"
    plain = Sample("trec", 0, "a b c", ["x"], ["x"], 3)
    assert len(build_input_ids(plain, tok, 10)) == 1 + 3  # no chat wrapper for few-shot tasks
