"""Download a model checkpoint (and optionally the datasets) into ``models/`` and ``data/``.

Examples::

    python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite
    python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite-Chat --data

Set ``HF_ENDPOINT=https://hf-mirror.com`` where huggingface.co is not reachable.
The pinned revisions are the ones all results in ``results/`` were produced with.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Revisions used for the published results (commit hashes on the Hugging Face hub).
PINNED = {
    "deepseek-ai/DeepSeek-V2-Lite": "604d5664dddd88a0433dbae533b7fe9472482de0",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", type=str, default=None, help="hub id of the checkpoint")
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--data", action="store_true", help="also fetch WikiText-103 and LongBench")
    args = ap.parse_args()

    if args.model:
        from huggingface_hub import snapshot_download

        target = REPO / "models" / args.model.split("/")[-1]
        revision = args.revision or PINNED.get(args.model)
        path = snapshot_download(
            args.model, revision=revision, local_dir=target,
            allow_patterns=["*.json", "*.safetensors", "LICENSE*", "README*"],
        )
        print(f"model {args.model} @ {revision or 'main'} -> {path}")
    if args.data:
        from datasets import load_dataset

        from mlakv.data import longbench

        for split in ("train", "validation", "test"):
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
            print(f"WikiText-103 {split}: {len(ds)} lines")
        print(f"LongBench -> {longbench.download()}")


if __name__ == "__main__":
    main()
