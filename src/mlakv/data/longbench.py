"""LongBench-E: loading, prompt construction and scoring for the English tasks we use.

LongBench (Bai et al., ACL 2024, https://github.com/THUDM/LongBench, MIT
licence) ships a length-stratified variant, LongBench-E, whose samples are
binned by context length into 0-4k, 4-8k and 8k+ words.  This module follows
the reference pipeline in ``third_party/longbench`` (``pred.py``, ``eval.py``,
``metrics.py``):

* prompt = the task template of ``dataset2prompt.json`` filled with the sample;
* prompts longer than the model's limit are truncated *in the middle* (first
  and last half of the token budget are kept);
* chat formatting is applied to all tasks except ``trec`` and ``triviaqa``
  (few-shot tasks, for which the reference skips it);
* greedy decoding with the task's ``dataset2maxlen.json`` token limit;
* scoring with the reference metric of each task; for ``trec`` and ``triviaqa``
  only the first line of the output is scored, as in ``eval.py``.

The metric functions below are re-implementations of the English metrics of
the reference ``metrics.py`` (same normalisation, same formulas); the reference
file itself imports Chinese tokenisers and ROUGE packages that are not needed
for the tasks used here.  ``tests/test_longbench_metrics.py`` checks them
against hand-computed values.
"""

from __future__ import annotations

import json
import random
import re
import string
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from mlakv.data.text import DATA_DIR

REFERENCE_DIR = Path(__file__).resolve().parents[3] / "third_party" / "longbench"

#: Tasks used in this project and their metric.  All have short answers, which
#: keeps generation cheap and makes exact scoring possible.
TASKS = {
    "hotpotqa": "qa_f1",
    "2wikimqa": "qa_f1",
    "multifieldqa_en": "qa_f1",
    "qasper": "qa_f1",
    "triviaqa": "qa_f1",
    "passage_retrieval_en": "retrieval",
    "trec": "classification",
}
NO_CHAT_TEMPLATE = {"trec", "triviaqa"}
FIRST_LINE_ONLY = {"trec", "triviaqa"}
BUCKETS = ("0-4k", "4-8k", "8k+")


@dataclass
class Sample:
    task: str
    index: int
    prompt: str
    answers: list[str]
    all_classes: list[str] | None
    length: int  # context length in words, as given by the benchmark

    @property
    def bucket(self) -> str:
        return BUCKETS[0] if self.length < 4000 else BUCKETS[1] if self.length < 8000 else BUCKETS[2]


def _reference_json(name: str) -> dict:
    return json.loads((REFERENCE_DIR / name).read_text())


def max_new_tokens(task: str) -> int:
    return int(_reference_json("dataset2maxlen.json")[task])


def download() -> Path:
    """Fetch and unpack the benchmark data (once); returns the directory with the JSONL files."""
    target = DATA_DIR / "longbench"
    if not (target / "data").exists():
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    return target / "data"


def load_task(task: str) -> list[Sample]:
    """All LongBench-E samples of ``task`` with their prompts filled in."""
    template = _reference_json("dataset2prompt.json")[task]
    samples = []
    with (download() / f"{task}_e.jsonl").open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            samples.append(
                Sample(
                    task=task, index=i, prompt=template.format(**row), answers=row["answers"],
                    all_classes=row.get("all_classes"), length=int(row["length"]),
                )
            )
    return samples


def stratified_subset(samples: list[Sample], per_bucket: int, seed: int = 0) -> list[Sample]:
    """``per_bucket`` samples from each length bucket (all of a bucket if it is smaller)."""
    rng = random.Random(seed)
    chosen = []
    for bucket in BUCKETS:
        pool = [s for s in samples if s.bucket == bucket]
        rng.shuffle(pool)
        chosen.extend(sorted(pool[:per_bucket], key=lambda s: s.index))
    return chosen


def chat_prompt(prompt: str) -> str:
    """DeepSeek-V2 chat format (the BOS token is added as an id by the caller)."""
    return f"User: {prompt}\n\nAssistant:"


def build_input_ids(sample: Sample, tokenizer, max_prompt_tokens: int) -> list[int]:
    """Token ids of a sample: middle truncation, then chat formatting where applicable."""
    ids = tokenizer.encode(sample.prompt)
    if len(ids) > max_prompt_tokens:
        half = max_prompt_tokens // 2
        text = tokenizer.decode(ids[:half]) + tokenizer.decode(ids[-half:])
    else:
        text = sample.prompt
    if sample.task not in NO_CHAT_TEMPLATE:
        text = chat_prompt(text)
    return tokenizer.encode(text, add_bos=True)


# ----------------------------------------------------------------------
# Metrics (English tasks), following third_party/longbench/metrics.py
# ----------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    """Lower-case, strip punctuation and articles, collapse whitespace."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str, **_) -> float:
    pred, gold = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    same = sum((Counter(pred) & Counter(gold)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def retrieval_score(prediction: str, ground_truth: str, **_) -> float:
    target = re.findall(r"Paragraph (\d+)", ground_truth)[0]
    numbers = re.findall(r"\d+", prediction)
    return sum(n == target for n in numbers) / len(numbers) if numbers else 0.0


def classification_score(prediction: str, ground_truth: str, all_classes=None, **_) -> float:
    matches = [c for c in all_classes if c in prediction]
    # A class name that is a substring of the true class does not count as a wrong match.
    matches = [m for m in matches if not (m in ground_truth and m != ground_truth)]
    return 1.0 / len(matches) if ground_truth in matches else 0.0


_METRICS = {"qa_f1": qa_f1_score, "retrieval": retrieval_score, "classification": classification_score}


def score(sample: Sample, prediction: str) -> float:
    """Score of one prediction in [0, 1]: the maximum over the reference answers."""
    if sample.task in FIRST_LINE_ONLY:
        prediction = prediction.lstrip("\n").split("\n")[0]
    metric = _METRICS[TASKS[sample.task]]
    return max(metric(prediction, a, all_classes=sample.all_classes) for a in sample.answers)
