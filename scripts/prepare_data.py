"""Tokenise the text the experiments need and store it under ``data/cache``.

Run this once on a machine with internet access (for example a cluster login
node).  Afterwards the experiment scripts read only the cached token tensors,
so they also run on compute nodes without network access.

    python scripts/prepare_data.py --tokenizer models/DeepSeek-V2-Lite [--full-train]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlakv.data import longbench
from mlakv.data.text import TextTokenizer, tokenized_articles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="directory with a tokenizer.json")
    ap.add_argument("--calibration-articles", type=int, default=400)
    ap.add_argument("--full-train", action="store_true",
                    help="also tokenise the whole training split (needed to train the small model)")
    args = ap.parse_args()
    tokenizer = TextTokenizer(args.tokenizer)
    jobs = [("test", None), ("validation", None), ("train", args.calibration_articles)]
    if args.full_train:
        jobs.append(("train", None))
    for split, limit in jobs:
        t0 = time.time()
        docs = tokenized_articles(tokenizer, split, limit)
        tokens = sum(d.numel() for d in docs)
        print(f"{split:10s} articles={len(docs):6d} tokens={tokens:10d} ({time.time() - t0:.0f} s)", flush=True)
    print(f"LongBench: {longbench.download()}")


if __name__ == "__main__":
    main()
