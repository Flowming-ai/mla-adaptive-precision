"""Tokeniser and WikiText-103 access.

Splits and their roles (kept strictly apart):

* ``train``  - calibration only (sensitivity tables, learned statistics);
* ``validation`` - choosing hyper-parameters of our method;
* ``test``   - every reported perplexity.

Tokenised splits are cached under ``data/cache`` because tokenising the
training split takes a few minutes.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

import torch

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_ARTICLE_HEADING = re.compile(r"^ = [^=].*[^=] = $")


class TextTokenizer:
    """Thin wrapper around a Hugging Face ``tokenizer.json`` (no remote code needed)."""

    def __init__(self, model_dir: str | Path, bos_token_id: int | None = None) -> None:
        from tokenizers import Tokenizer

        self.path = Path(model_dir) / "tokenizer.json"
        self._tok = Tokenizer.from_file(str(self.path))
        self._tok.no_truncation()
        self._tok.no_padding()
        self.bos_token_id = bos_token_id
        self.vocab_size = self._tok.get_vocab_size()

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=True)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()[:12]


def wikitext_articles(split: str, max_articles: int | None = None) -> list[str]:
    """Articles of a WikiText-103 split (raw version), each as one string."""
    from datasets import load_dataset

    data = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    articles: list[str] = []
    current: list[str] = []
    for line in data["text"]:
        if _ARTICLE_HEADING.match(line.rstrip("\n")) and current:
            articles.append("".join(current))
            current = []
            if max_articles is not None and len(articles) >= max_articles:
                break
        current.append(line)
    else:
        if current:
            articles.append("".join(current))
    return articles


def tokenized_articles(
    tokenizer: TextTokenizer, split: str, max_articles: int | None = None
) -> list[torch.Tensor]:
    """Token tensors of the articles of a split, cached on disk."""
    cache = DATA_DIR / "cache" / f"wikitext103_{split}_{max_articles}_{tokenizer.fingerprint()}.pt"
    if cache.exists():
        return torch.load(cache)
    docs = [torch.tensor(tokenizer.encode(a), dtype=torch.long) for a in wikitext_articles(split, max_articles)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(docs, cache)
    return docs


def token_windows(
    docs: list[torch.Tensor],
    window: int,
    count: int | None = None,
    bos_token_id: int | None = None,
    seed: int = 0,
    shuffle: bool = False,
) -> list[torch.Tensor]:
    """Non-overlapping windows of ``window`` tokens cut from the concatenated documents.

    With a ``bos_token_id`` every window starts with it (and holds ``window - 1``
    text tokens).  ``shuffle`` picks ``count`` windows at random instead of the
    first ones.
    """
    stream = torch.cat(docs)
    body = window - (1 if bos_token_id is not None else 0)
    starts = list(range(0, stream.numel() - body + 1, body))
    if shuffle:
        random.Random(seed).shuffle(starts)
    if count is not None:
        starts = starts[:count]
    out = []
    for s in starts:
        piece = stream[s : s + body]
        if bos_token_id is not None:
            piece = torch.cat([torch.tensor([bos_token_id]), piece])
        out.append(piece)
    return out
