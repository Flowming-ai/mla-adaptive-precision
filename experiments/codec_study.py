"""Which storage format suits the content latent?  A design study in simulation.

The first measurements with DeepSeek-V2-Lite showed that uniform 4-bit codes
with one range per token lose 0.34 nats on the content latent while the same
codes are free on the RoPE key, and that an asymmetric round-to-nearest
quantiser with groups of 64 (the quantiser of QuantMLA) loses fifty times less
at the same width.  This script separates the possible causes.  Every candidate
is a combination of

* a **rounding rule**: ``rise`` (mid-rise, no zero level; nested by bit shifts:
  256/16/4 levels), ``tread`` (mid-tread, symmetric with a zero level; nested by
  integer division because 255 = 17 * 15 and 15 = 5 * 3: 255/15/3 levels),
  ``arise`` (mid-rise over the range ``[min, max]`` of the group instead of
  ``[-max|x|, max|x|]``: nested like ``rise``, two stored numbers per group) or
  ``affine`` (QuantMLA's quantiser, not nested);
* a **group size**: one range per token (512) or per 64 coordinates;
* a **basis** in which the latent is quantised: as it is, with every channel
  divided by its root-mean-square value (``eq``), after a randomised Hadamard
  rotation (``had``), or both (``eqhad``).  A change of basis ``T`` costs
  nothing at read time in MLA: the cache holds ``T c``, and ``T^-1`` is folded
  into the two matrices that touch the latent (``W_UK`` and ``W_UV``).

Two things are measured:

1. statistics of the latents on calibration text (training split) and, for
   every candidate and layer, two properties of its quantisation error ``e``
   (``results/codec_study_<model>_latents.csv``): the relative error
   ``E|e|^2 / E|x|^2`` and the relative *bias* ``|E e|^2 / E|x|^2``, the part of
   the error that is the same for every token.  The distinction matters
   because an attention output is a weighted mean over tokens: an error with
   zero mean averages out, a bias passes through unchanged;
2. the loss increase of every candidate when all layers use it, on the test
   split, with the protected window of our cache
   (``results/codec_study_<model>.csv``).

Candidates are named ``<rule><bits>.g<group>[.<basis>]`` for the content latent
(the RoPE key is then stored with 8-bit codes, which are lossless) and
``R:<rule><bits>[.g<group>][.eq]`` for the RoPE key (content latent then 8-bit;
the default group is the whole key).  The RoPE
key cannot be rotated freely: it consists of ``d_r / 2`` planes that the
position encoding turns by different angles, and only a scaling of whole planes
commutes with that.  ``.eq`` divides every plane by its root-mean-square value,
which can be folded into the projection weights on both sides.

Example::

    python experiments/codec_study.py --model models/DeepSeek-V2-Lite
"""

from __future__ import annotations

import argparse
import time
import traceback

import torch

from mlakv.data.text import token_windows, tokenized_articles
from mlakv.eval.ppl import compare, window_losses
from mlakv.model.basis import hadamard_rotation
from mlakv.quant.candidates import CONTENT, ROPE, content_codec, one_scale_per_token, rope_codec
from mlakv.quant.codecs import Codec, NestedInt
from mlakv.quant.readspec import StaticReadSpec
from mlakv.utils.run import RESULTS, load_model, model_tag, write_rows


class Probe(StaticReadSpec):
    """A read specification that reads exactly and keeps the latents it is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.c: list[torch.Tensor] = []
        self.k_r: list[torch.Tensor] = []

    def versions(self, c, k_r):
        self.c.append(c.float().reshape(-1, c.shape[-1]))
        self.k_r.append(k_r.float().reshape(-1, k_r.shape[-1]))
        return [(c, k_r)]

    @property
    def select(self):
        return None


def crest(x: torch.Tensor) -> torch.Tensor:
    """Largest magnitude of every token divided by its root-mean-square value."""
    return x.abs().amax(-1) / x.pow(2).mean(-1).sqrt().clamp(min=1e-12)


def relative_error(codec: Codec, x: torch.Tensor) -> tuple[float, float]:
    """Error of ``codec`` on the tokens ``x [N, D]``: ``(E|e|^2, |E e|^2) / E|x|^2``.

    The second number is the energy of the mean error over the tokens (the
    bias); it is part of the first.
    """
    e = codec.qdq(x).float() - x
    energy = x.pow(2).sum(-1).mean().clamp(min=1e-20)
    return (e.pow(2).sum(-1).mean() / energy).item(), (e.mean(0).pow(2).sum() / energy).item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--windows", type=int, default=24, help="test windows for the loss")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--stat-windows", type=int, default=4, help="calibration windows for the statistics")
    ap.add_argument("--stat-length", type=int, default=2048)
    ap.add_argument("--articles", type=int, default=400, help="training articles the statistics draw from")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", nargs="+", default=None, help="default: all")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model, basis=False)  # the study compares bases itself
    cfg = model.config
    L, d_c, d_r = cfg.num_hidden_layers, cfg.kv_lora_rank, cfg.qk_rope_head_dim
    tag = f"{model_tag(args.model)}{args.tag}"

    content = [one_scale_per_token(n, d_c) for n in CONTENT]
    rope = list(ROPE)
    if args.candidates is not None:
        content = [one_scale_per_token(n, d_c) for n in args.candidates if not n.startswith("R:")]
        rope = [n for n in args.candidates if n.startswith("R:")]

    # ---- 1. latents of calibration text: statistics and quantisation error ----
    docs = tokenized_articles(tokenizer, "train", max_articles=args.articles)
    probes = [Probe() for _ in range(L)]
    for w in token_windows(docs, args.stat_length, args.stat_windows, cfg.bos_token_id, seed=args.seed):
        model(w.unsqueeze(0).to(model.device), read_spec=probes)
    gains = [block.self_attn.kv_a_layernorm.weight.float() for block in model.layers]
    rms, planes, rotations, rope_rotations, stat_rows = [], [], [], [], []
    for layer, probe in enumerate(probes):
        c, k_r = torch.cat(probe.c), torch.cat(probe.k_r)
        probe.c, probe.k_r = [], []
        channel = c.pow(2).mean(0).sqrt().clamp(min=1e-6)
        rotation = hadamard_rotation(d_c, args.seed + layer).float().to(c.device)
        half = d_r // 2
        plane = ((k_r[:, :half].pow(2) + k_r[:, half:].pow(2)).mean(0) / 2).sqrt().clamp(min=1e-6)
        rope_rotations.append(hadamard_rotation(d_r, args.seed + 1000 + layer).float().to(c.device))
        rms.append(channel)
        planes.append(plane)
        rotations.append(rotation)
        energy = c.pow(2)
        row = {
            "layer": layer,
            "tokens": c.shape[0],
            "c_crest_median": crest(c).median().item(),
            "c_crest_p95": crest(c).quantile(0.95).item(),
            "c_crest_median_eq": crest(c / channel).median().item(),
            "c_crest_median_had": crest(c @ rotation.T).median().item(),
            "c_top8_energy": (energy.topk(8, dim=-1).values.sum(-1) / energy.sum(-1)).median().item(),
            "c_kurtosis": ((c / c.pow(2).mean().sqrt()).pow(4).mean()).item(),
            "c_channel_rms_max_over_median": (channel.max() / channel.median()).item(),
            "r_crest_median": crest(k_r).median().item(),
            "r_crest_p95": crest(k_r).quantile(0.95).item(),
            "r_crest_median_eq": crest(k_r / torch.cat([plane, plane])).median().item(),
            "r_crest_median_had": crest(k_r @ hadamard_rotation(d_r, args.seed + 1000 + layer).float().to(c.device).T).median().item(),
            "r_kurtosis": ((k_r / k_r.pow(2).mean().sqrt()).pow(4).mean()).item(),
            "r_plane_rms_max_over_median": (plane.max() / plane.median()).item(),
        }
        for name in content:
            codec = content_codec(name, channel, rotation, gains[layer])
            row[f"err:{name}"], row[f"bias:{name}"] = relative_error(codec, c)
        for name in rope:
            row[f"err:{name}"], row[f"bias:{name}"] = relative_error(
                rope_codec(name, plane, d_r, rope_rotations[layer]), k_r)
        stat_rows.append(row)
        print(f"layer {layer:2d}: crest {row['c_crest_median']:5.1f} (eq {row['c_crest_median_eq']:5.1f}, "
              f"had {row['c_crest_median_had']:4.1f}), top-8 energy {row['c_top8_energy']:.2f}, "
              f"RoPE crest {row['r_crest_median']:4.1f} (eq {row['r_crest_median_eq']:4.1f})", flush=True)
    write_rows(RESULTS / f"codec_study_{tag}_latents.csv", stat_rows, vars(args))
    del probes

    # ---- 2. loss on the test split when every layer uses the candidate ----
    docs = tokenized_articles(tokenizer, "test")
    windows = token_windows(docs, args.length, args.windows, cfg.bos_token_id)
    skip = (args.recent_pages + 1) * args.page_size
    edges = [e for e in (512, 1024, 2048) if e < args.length]
    protect = {"recent_pages": args.recent_pages, "sink_pages": args.sink_pages, "page_size": args.page_size}
    lossless_c = NestedInt("i8", 8, d_c)
    lossless_r = NestedInt("i8", 8, min(64, d_r))
    base = window_losses(model, windows)
    meta = {**vars(args), "windows_used": len(windows), "skip_first": skip}
    rows = []
    for name in content + rope:
        t0 = time.time()
        if name.startswith("R:"):
            r_codecs = [rope_codec(name, planes[i], d_r, rope_rotations[i]) for i in range(L)]
            spec = [StaticReadSpec(content=lossless_c, rope=r_codecs[i], **protect) for i in range(L)]
            size = L * (lossless_c.bytes_per_token(d_c) + r_codecs[0].bytes_per_token(d_r))
        else:
            codecs = [content_codec(name, rms[i], rotations[i], gains[i]) for i in range(L)]
            spec = [StaticReadSpec(content=codecs[i], rope=lossless_r, **protect) for i in range(L)]
            size = L * (codecs[0].bytes_per_token(d_c) + lossless_r.bytes_per_token(d_r))
        error = sum(r[f"err:{name}"] for r in stat_rows) / L
        bias = sum(r[f"bias:{name}"] for r in stat_rows) / L
        row = {"candidate": name, "path": "rope" if name.startswith("R:") else "content",
               "bytes_per_token": size, "mean_relative_error": error, "mean_relative_bias": bias}
        try:
            row.update(compare(base, window_losses(model, windows, spec), skip_first=skip, bucket_edges=edges))
        except Exception as failure:  # noqa: BLE001  one failing candidate must not lose the others
            traceback.print_exc()
            row["error"] = repr(failure)
            rows.append(row)
            continue
        rows.append(row)
        print(f"{name:22s} {size:7.0f} B/tok  error {error:8.5f}  bias {bias:8.5f}  ppl {row['ppl']:9.4f}  "
              f"dnll {row['dnll']:+.5f} +- {row['dnll_se']:.5f}   ({time.time() - t0:.0f} s)", flush=True)
        write_rows(RESULTS / f"codec_study_{tag}.csv", rows, meta)
    write_rows(RESULTS / f"codec_study_{tag}.csv", rows, meta)
    failed = [row["candidate"] for row in rows if row.get("error")]
    if failed:
        raise SystemExit(f"{len(failed)} candidates failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
