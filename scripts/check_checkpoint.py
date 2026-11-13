"""Check a downloaded checkpoint against the model definition without loading any weights.

Example::

    python scripts/check_checkpoint.py models/DeepSeek-V2-Lite

Only the JSON headers of the safetensors shards are read (a few hundred
kilobytes), and the model is built on PyTorch's ``meta`` device, which tracks
shapes but allocates no memory.  The check therefore takes about a second and
needs neither a GPU nor the 31 GB of RAM that the weights occupy, so it can run
on a laptop or on a cluster login node before a job is queued.

It reports

* the pinned revision the files were downloaded from (``REVISION``),
* every checkpoint tensor that the model has no place for,
* every model parameter that the checkpoint does not provide,
* every pair whose shapes differ,

and exits with status 1 if any of the three lists is non-empty.  The name
translation is the one :func:`mlakv.model.loader.load_checkpoint` uses, so a
checkpoint that passes here loads.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlakv.config import MLAConfig
from mlakv.model.loader import expected_parameter_names, map_reference_name
from mlakv.model.transformer import MLATransformer


def safetensors_header(path: Path) -> dict[str, dict]:
    """Return ``{tensor name: {"dtype", "shape", "data_offsets"}}`` of one safetensors file.

    The format starts with the header length as an unsigned 64-bit little-endian
    integer, followed by that many bytes of JSON.
    """
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def check(directory: Path) -> int:
    config = MLAConfig.from_json(directory / "config.json")
    model = MLATransformer(config, device="meta", dtype=torch.bfloat16)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}

    index = directory / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in directory.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors files in {directory}")

    written: set[str] = set()
    unexpected: list[str] = []
    mismatched: list[str] = []
    dtypes: Counter[str] = Counter()
    n_values = 0
    for shard in shards:
        for reference_name, info in safetensors_header(directory / shard).items():
            shape = tuple(info["shape"])
            dtypes[info["dtype"]] += 1
            n_values += int(torch.tensor(shape).prod()) if shape else 1
            name, expert, transposed = map_reference_name(reference_name)
            if name not in shapes:
                unexpected.append(reference_name)
                continue
            want = shapes[name] if expert is None else shapes[name][1:]
            have = shape[::-1] if transposed else shape
            if want != have:
                mismatched.append(f"{reference_name}: checkpoint {shape} vs model {want}")
            written.add(name if expert is None else f"{name}[{expert}]")
    missing = sorted(expected_parameter_names(model) - written)

    revision = directory / "REVISION"
    print(f"checkpoint : {directory}")
    print(f"revision   : {revision.read_text().strip() if revision.exists() else 'unknown (no REVISION file)'}")
    print(f"shards     : {len(shards)}")
    print(f"tensors    : {sum(dtypes.values())} ({', '.join(f'{k} x{v}' for k, v in sorted(dtypes.items()))})")
    print(f"values     : {n_values / 1e9:.3f} billion in the checkpoint, "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.3f} billion in the model")
    print(f"layers     : {config.num_hidden_layers}, cache widths d_c = {config.kv_lora_rank}, "
          f"d_r = {config.qk_rope_head_dim}")
    for title, items in (("unexpected", unexpected), ("missing", missing), ("shape mismatch", mismatched)):
        print(f"{title:<11}: {len(items)}")
        for item in items[:10]:
            print(f"    {item}")
    ok = not (unexpected or missing or mismatched)
    print("RESULT     : " + ("OK, the checkpoint matches the model definition" if ok else "MISMATCH"))
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("directory", type=Path, help="local checkpoint directory, e.g. models/DeepSeek-V2-Lite")
    args = ap.parse_args()
    raise SystemExit(check(args.directory))


if __name__ == "__main__":
    main()
