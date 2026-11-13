"""Choose the basis in which a checkpoint caches its latents and store it with the weights.

MLA reads a cached content latent only through two matrices, so the cache may
hold ``T c`` instead of ``c`` at no cost per read (:mod:`mlakv.model.basis`).
This script builds the per-layer bases and writes them to
``<model>/latent_basis.pt``.  From then on every experiment that loads the
checkpoint uses the basis, and records it in the metadata of its results;
``MLAKV_NO_BASIS=1`` in the environment makes an experiment ignore the file.

The default is a randomised Hadamard rotation of the content latent and of the
rotated RoPE key, which needs no data.  The data-dependent choices (``eq``, ``eqhad`` for the content
latent, ``eq`` for the RoPE key) take their statistics from the WikiText-103
training split - the same text the sensitivity calibration uses, and nothing
that is evaluated.

Example::

    python scripts/fit_basis.py --model models/DeepSeek-V2-Lite
"""

from __future__ import annotations

import argparse

from mlakv.data.text import token_windows, tokenized_articles
from mlakv.model.basis import BASIS_FILE, make_basis, save_basis
from mlakv.utils.run import load_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--content", default="hadamard", choices=["none", "hadamard", "nhad", "eq", "eqhad"])
    ap.add_argument("--rope", default="hadamard", choices=["none", "hadamard", "eq"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--windows", type=int, default=8, help="calibration windows (data-dependent bases only)")
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--articles", type=int, default=400, help="training articles the windows are drawn from")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model, basis=False)
    windows = None
    if args.content in ("eq", "eqhad") or args.rope == "eq":
        docs = tokenized_articles(tokenizer, "train", max_articles=args.articles)
        windows = token_windows(docs, args.length, args.windows, model.config.bos_token_id, args.seed, shuffle=True)
    bases, meta = make_basis(model, windows, content=args.content, rope=args.rope, seed=args.seed)
    path = save_basis(args.model, bases, meta)
    print(f"wrote {path} ({BASIS_FILE}): {meta}")


if __name__ == "__main__":
    main()
