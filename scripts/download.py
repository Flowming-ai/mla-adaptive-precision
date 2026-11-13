"""Download a model checkpoint (and optionally the datasets) into ``models/`` and ``data/``.

Examples::

    python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite
    python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite-Chat --data

Checkpoint files are fetched with ``curl`` (resumable) from the pinned
revision and every large file is checked against the SHA-256 that the
Hugging Face hub publishes for it; a file is only accepted if the hash
matches.  This needs nothing but the Python standard library, so it also runs
on a cluster login node before any environment exists.  Set
``HF_ENDPOINT=https://hf-mirror.com`` where huggingface.co is not reachable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

# Revisions used for the published results (commit hashes on the Hugging Face hub).
PINNED = {
    "deepseek-ai/DeepSeek-V2-Lite": "604d5664dddd88a0433dbae533b7fe9472482de0",
    "deepseek-ai/DeepSeek-V2-Lite-Chat": "85864749cd611b4353ce1decdb286193298f64c7",
}
WANTED_SUFFIXES = (".json", ".safetensors")
WANTED_NAMES = ("LICENSE", "README.md")


def _get_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "mlakv-download"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_model(model: str, revision: str | None, target: Path) -> str:
    """Download ``model`` at ``revision`` into ``target``; returns the resolved commit hash."""
    info = _get_json(f"{ENDPOINT}/api/models/{model}/revision/{revision or 'main'}")
    commit = info["sha"]
    tree = _get_json(f"{ENDPOINT}/api/models/{model}/tree/{commit}?recursive=1")
    files = [f for f in tree if f["type"] == "file"
             and (f["path"].endswith(WANTED_SUFFIXES) or f["path"] in WANTED_NAMES)]
    target.mkdir(parents=True, exist_ok=True)
    total = sum(f["size"] for f in files)
    print(f"{model} @ {commit}: {len(files)} files, {total / 2**30:.1f} GiB -> {target}", flush=True)
    for f in files:
        path = target / f["path"]
        expected = (f.get("lfs") or {}).get("oid")  # SHA-256 of large files
        if path.exists() and path.stat().st_size == f["size"] and (
            expected is None or _sha256(path) == expected
        ):
            print(f"  ok       {f['path']}", flush=True)
            continue
        url = f"{ENDPOINT}/{model}/resolve/{commit}/{f['path']}"
        for attempt in range(1, 6):
            subprocess.run(
                ["curl", "-L", "-sS", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "5",
                 "-o", str(path), url],
                check=False,
            )
            size_ok = path.exists() and path.stat().st_size == f["size"]
            if size_ok and (expected is None or _sha256(path) == expected):
                print(f"  fetched  {f['path']} ({f['size'] / 2**20:.0f} MiB)", flush=True)
                break
            if size_ok:  # right size, wrong content: start over instead of resuming
                path.unlink()
            print(f"  retry {attempt} for {f['path']}", flush=True)
        else:
            raise SystemExit(f"could not fetch {f['path']} with a matching checksum")
    (target / "REVISION").write_text(commit + "\n")
    return commit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", type=str, default=None, help="hub id of the checkpoint")
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--data", action="store_true", help="also fetch WikiText-103 and LongBench")
    args = ap.parse_args()

    if args.model:
        target = REPO / "models" / args.model.split("/")[-1]
        fetch_model(args.model, args.revision or PINNED.get(args.model), target)
    if args.data:
        sys.path.insert(0, str(REPO / "src"))
        from datasets import load_dataset

        from mlakv.data import longbench

        for split in ("train", "validation", "test"):
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
            print(f"WikiText-103 {split}: {len(ds)} lines")
        print(f"LongBench -> {longbench.download()}")


if __name__ == "__main__":
    main()
