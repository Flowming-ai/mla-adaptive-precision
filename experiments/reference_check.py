"""The released checkpoint in our implementation versus the reference implementation.

The unit tests prove that our model equals the Hugging Face reference code for
a miniature model with random weights.  This script repeats the comparison
where it matters: with the released weights, on real text, on the GPU.

The yardstick is the reference class of ``third_party/deepseek_v2`` in
float32, loaded with its own ``from_pretrained`` (so independent of our
loader).  Four runs on the same windows of the WikiText-103 test split are
compared with it, one row each:

==============  ========  ============  =========================================
implementation  dtype     attention     what the row shows
==============  ========  ============  =========================================
ours            float32   decompressed  our loader and our layers reproduce the
                                        reference operation by operation
ours            float32   latent        the absorbed form (the path every
                                        experiment uses) is the same function
ours            bfloat16  latent        our model in the reference basis
ours            bfloat16  latent+basis  the configuration the experiments run in,
                                        if the checkpoint has a latent basis
                                        (``latent_basis.pt``): same function,
                                        cache entries in another basis
reference       bfloat16  decompressed  the released model as it is normally run;
                                        the size of a bfloat16 rounding effect
==============  ========  ============  =========================================

The bfloat16 rows belong together: bfloat16 arithmetic moves the logits of
either implementation away from the float32 result, and our bfloat16 runs
should be no further from it than the reference's own bfloat16 run.

Two models never exist at the same time (63 GB each in float32 for
DeepSeek-V2-Lite); the logits are kept on the host in between.

Output: ``results/reference_check_<model>.csv``.  Losses are next-token
negative log-likelihoods in nats; ``kl_mean`` is the mean divergence of the
float32 reference distribution from the row's distribution per position;
``logit_std`` is the spread of the reference logits at a position, as the scale
for the logit differences.

Example::

    python experiments/reference_check.py --model models/DeepSeek-V2-Lite
"""

from __future__ import annotations

import argparse
import functools
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mlakv.config import MLAConfig
from mlakv.data.text import TextTokenizer, token_windows, tokenized_articles
from mlakv.model.basis import load_basis
from mlakv.model.loader import load_checkpoint
from mlakv.utils.reference import load_reference_checkpoint, reference_logits
from mlakv.utils.run import RESULTS, model_tag, write_rows


def windows_for(args, config: MLAConfig) -> list[torch.Tensor]:
    """Token windows of real text, or random tokens if the directory has no tokenizer."""
    if (Path(args.model) / "tokenizer.json").exists():
        tokenizer = TextTokenizer(args.model, bos_token_id=config.bos_token_id)
        docs = tokenized_articles(tokenizer, "test")
        return token_windows(docs, args.length, args.windows, config.bos_token_id)
    print("no tokenizer in the checkpoint directory: random tokens (smoke test only)")
    g = torch.Generator().manual_seed(0)
    return [torch.randint(0, config.vocab_size, (args.length,), generator=g) for _ in range(args.windows)]


@torch.no_grad()
def collect(forward, windows: list[torch.Tensor], device: str, **kwargs) -> list[torch.Tensor]:
    """Run ``forward(ids, **kwargs)`` on every window; logits ``[T, V]`` as float32 on the host."""
    return [forward(w.unsqueeze(0).to(device), **kwargs)[0].float().cpu() for w in windows]


def release(device: str) -> None:
    """Return the memory of a model that was just dropped."""
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def compare(reference: list[torch.Tensor], got: list[torch.Tensor], windows: list[torch.Tensor]) -> dict:
    """Agreement of two lists of logits ``[T, V]`` on the same windows.

    Losses are next-token negative log-likelihoods in nats, evaluated in float64.
    """
    nll_r, nll_g, kl, top1 = [], [], [], []
    max_abs, sum_abs, sum_sq, count = 0.0, 0.0, 0.0, 0
    for ref, out, ids in zip(reference, got, windows):
        diff = (out - ref).abs()
        max_abs = max(max_abs, diff.max().item())
        sum_abs += diff.double().sum().item()
        # Spread of the reference logits at a position, as the scale of the differences.
        sum_sq += ref.double().var(dim=-1).sum().item()
        count += ref.shape[0]
        logp_r = F.log_softmax(ref[:-1].double(), dim=-1)
        logp_g = F.log_softmax(out[:-1].double(), dim=-1)
        target = ids[1:].unsqueeze(-1)
        nll_r.append(-logp_r.gather(-1, target).squeeze(-1))
        nll_g.append(-logp_g.gather(-1, target).squeeze(-1))
        kl.append((logp_r.exp() * (logp_r - logp_g)).sum(-1))
        top1.append((ref.argmax(-1) == out.argmax(-1)).double())
    nll_r, nll_g, kl, top1 = (torch.cat(x) for x in (nll_r, nll_g, kl, top1))
    values = count * reference[0].shape[-1]
    return {
        "tokens": nll_r.numel(),
        "nll_reference": nll_r.mean().item(),
        "nll": nll_g.mean().item(),
        "ppl_reference": math.exp(nll_r.mean().item()),
        "ppl": math.exp(nll_g.mean().item()),
        "nll_mean_abs_diff": (nll_g - nll_r).abs().mean().item(),
        "nll_max_abs_diff": (nll_g - nll_r).abs().max().item(),
        "kl_mean": kl.mean().item(),
        "top1_agreement": top1.mean().item(),
        "logit_mean_abs_diff": sum_abs / values,
        "logit_max_abs_diff": max_abs,
        "logit_std": math.sqrt(sum_sq / count),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--length", type=int, default=1024, help="tokens per window")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    config = MLAConfig.from_json(Path(args.model) / "config.json")
    windows = windows_for(args, config)
    print(f"{len(windows)} windows of {args.length} tokens")

    rows = []

    def report(implementation: str, dtype: torch.dtype, attention: str, got: list[torch.Tensor]) -> None:
        """Add the comparison of one run with the float32 reference to the table."""
        name = str(dtype).removeprefix("torch.")
        row = {"implementation": implementation, "dtype": name, "attention": attention,
               "against": "reference float32", **compare(expected, got, windows)}
        rows.append(row)
        print(f"  {implementation:9s} {name:9s} {attention:12s} ppl {row['ppl']:.4f} "
              f"(reference {row['ppl_reference']:.4f})  "
              f"|dnll| mean {row['nll_mean_abs_diff']:.2e} max {row['nll_max_abs_diff']:.2e}  "
              f"KL {row['kl_mean']:.2e}  top-1 agreement {100 * row['top1_agreement']:.2f}%  "
              f"|dlogit| mean {row['logit_mean_abs_diff']:.2e} max {row['logit_max_abs_diff']:.2e} "
              f"(logit std {row['logit_std']:.2f})", flush=True)

    # The yardstick, then the same class in bfloat16.
    expected: list[torch.Tensor] = []
    for dtype in (torch.float32, torch.bfloat16):
        t0 = time.time()
        reference = load_reference_checkpoint(args.model, args.device, dtype)
        name = str(dtype).removeprefix("torch.")
        print(f"reference implementation loaded in {name} ({time.time() - t0:.0f} s)", flush=True)
        got = collect(functools.partial(reference_logits, reference), windows, args.device)
        reference = None
        release(args.device)
        if dtype == torch.float32:
            expected = got
        else:
            report("reference", dtype, "decompressed", got)

    # Our implementation.  ``attn="reference"`` is our copy of the decompressed
    # attention; the table calls it by what it does.
    for dtype, paths in ((torch.float32, ("reference", "latent")), (torch.bfloat16, ("latent",))):
        t0 = time.time()
        ours = load_checkpoint(args.model, args.device, dtype)
        name = str(dtype).removeprefix("torch.")
        print(f"our implementation loaded in {name} ({time.time() - t0:.0f} s)", flush=True)
        for path in paths:
            report("ours", dtype, "decompressed" if path == "reference" else path,
                   collect(ours, windows, args.device, attn=path))
        stored = load_basis(args.model)
        if stored is not None:
            ours.set_latent_basis(*stored)
            report("ours", dtype, "latent+basis", collect(ours, windows, args.device, attn="latent"))
        ours = None
        release(args.device)
    write_rows(RESULTS / f"reference_check_{model_tag(args.model)}.csv", rows, vars(args))


if __name__ == "__main__":
    main()
