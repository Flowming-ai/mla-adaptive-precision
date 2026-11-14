"""Helpers shared by the experiment scripts (model loading, result files)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import torch

from mlakv.config import MLAConfig
from mlakv.data.text import TextTokenizer
from mlakv.model.basis import load_basis
from mlakv.model.loader import load_checkpoint
from mlakv.model.transformer import MLATransformer
from mlakv.policy.plan import CacheGeometry
from mlakv.quant.codecs import default_tread
from mlakv.utils.env import environment

REPO = Path(__file__).resolve().parents[3]
# All experiment scripts write below this directory.  ``MLAKV_RESULTS`` redirects
# them, which the smoke pipeline uses to keep its throw-away numbers apart from
# the measurements in ``results/``.
RESULTS = Path(os.environ.get("MLAKV_RESULTS") or REPO / "results")


TINY_RANDOM = "tiny-random"

# Facts about the loaded model that every result file of the process records
# (filled by load_model, written by write_rows).
_RUN_CONTEXT: dict = {}


def tiny_random_model(device: str = "cuda", seed: int = 0) -> MLATransformer:
    """A randomly initialised miniature model for smoke-testing the experiment scripts.

    It has the cache widths of DeepSeek-V2-Lite's little brother used in the
    unit tests, but 64-token pages work with it.  Results obtained with it are
    meaningless as measurements; it only proves that a script runs end to end.
    """
    from mlakv.config import tiny_test_config

    config = tiny_test_config()
    config.kv_lora_rank, config.qk_rope_head_dim = 128, 64  # wide enough for 2-bit streams
    torch.manual_seed(seed)
    model = MLATransformer(config, device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.2)
    return model.requires_grad_(False)


def load_model(model_dir: str | Path, device: str = "cuda",
               basis: bool = True) -> tuple[MLATransformer, TextTokenizer | None]:
    """Load a checkpoint in bfloat16 together with its tokenizer.

    If the checkpoint directory holds a latent basis (``latent_basis.pt``,
    written by ``scripts/fit_basis.py``) the model caches its latents in that
    basis; ``basis=False``, or the environment variable ``MLAKV_NO_BASIS=1``,
    ignores the file.  Which of the two happened is recorded in the metadata
    of every result file.

    The special name ``tiny-random`` returns :func:`tiny_random_model` and no
    tokenizer; scripts then use random token documents.
    """
    _RUN_CONTEXT["latent_basis"] = None
    if str(model_dir) == TINY_RANDOM:
        return tiny_random_model(device), None
    model = load_checkpoint(model_dir, device=device, dtype=torch.bfloat16)
    stored = load_basis(model_dir) if basis and not os.environ.get("MLAKV_NO_BASIS") else None
    if stored is not None:
        model.set_latent_basis(*stored)
        _RUN_CONTEXT["latent_basis"] = stored[1]
        print(f"latent basis: {stored[1]}", flush=True)
    tokenizer = TextTokenizer(model_dir, bos_token_id=model.config.bos_token_id)
    return model, tokenizer


def documents_for(model: MLATransformer, tokenizer: TextTokenizer | None, split: str,
                  max_articles: int | None = None, seed: int = 0) -> list[torch.Tensor]:
    """Tokenised WikiText-103 articles, or random token documents for the smoke model."""
    if tokenizer is None:
        g = torch.Generator().manual_seed(seed + hash(split) % 1000)
        return [torch.randint(2, model.config.vocab_size, (20000,), generator=g) for _ in range(8)]
    from mlakv.data.text import tokenized_articles

    return tokenized_articles(tokenizer, split, max_articles)


def check_same_basis(table, model: MLATransformer) -> None:
    """Refuse a sensitivity table that was measured in another latent basis than the model uses.

    The loss a quantiser causes depends on the basis of the latents, so a
    table and a model only belong together if they agree on it.
    """
    if table is None:
        return
    measured, used = table.meta.get("latent_basis"), model.latent_basis_meta
    if measured != used:
        raise ValueError(f"the sensitivity table was measured with latent basis {measured}, "
                         f"the model uses {used}: calibrate again")
    codes = "tread" if default_tread() else "rise"
    if table.meta.get("codes", "rise") != codes:
        raise ValueError(f"the sensitivity table was measured with {table.meta.get('codes', 'rise')} "
                         f"codes, this run uses {codes} codes: calibrate again")


def model_tag(model_dir: str | Path) -> str:
    """File-name friendly model name, e.g. ``deepseek-v2-lite``."""
    return Path(model_dir).name.lower().replace("_", "-")


def geometry_of(config: MLAConfig, content_group: int = 64) -> CacheGeometry:
    """Cache geometry of a model.  ``content_group = 0`` means one scale per token
    for the content latent (the group is the whole latent, whatever its width)."""
    d_c, d_r = config.kv_lora_rank, config.qk_rope_head_dim
    group = d_c if content_group in (0, None) or content_group > d_c else content_group
    return CacheGeometry(d_c, d_r, content_group=group, rope_group=min(64, d_r), tread=default_tread())


def recorded_settings_agree(recorded: dict, settings: dict) -> bool:
    """Whether the settings saved with an interrupted experiment allow it to be continued.

    Every entry of ``settings`` must be recorded with the same value; the
    record may hold more (a resumable script adds what it learns after loading
    the model).  Comparing the two dictionaries for equality instead made the
    serving experiment start again whenever it was extended by more seeds.
    """
    missing = object()
    return all(recorded.get(key, missing) == value for key, value in settings.items())


def file_digest(path: str | Path) -> str:
    """First 16 hex digits of the SHA-256 of a file: identifies its content in resume records."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_rows(path: str | Path, rows: Iterable[dict], meta: dict | None = None) -> Path:
    """Write ``rows`` as CSV and the run's environment (plus ``meta``) next to it as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    # Written to a temporary file and renamed: a reader (or a job that is
    # stopped at its time limit) never sees a half-written result file.
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    info = environment()
    info.update(_RUN_CONTEXT)
    info["codes"] = "tread" if default_tread() else "rise"
    info["meta"] = meta or {}
    path.with_name(path.stem + "_env.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    return path


def save_atomic(obj, path: str | Path) -> None:
    """``torch.save`` through a temporary file, so that ``path`` is always a complete file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
