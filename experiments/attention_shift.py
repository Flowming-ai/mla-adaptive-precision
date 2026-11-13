"""What a storage format does to the attention of a layer.

``codec_study.py`` measures what a format costs in the end; this script looks
at the mechanism.  One layer at a time, with the hidden states of the exact
model, the content latents outside the protected window are replaced by what a
candidate format reads back, and the attention of late query positions is
recomputed.  Tokens inside the protected window (the page being written, the
pages just before it and the first page) keep their exact latents, as in the
cache, so quantised and exact tokens compete in the same softmax.

Per layer and candidate, means over queries and heads (and the worst head):

``kl``            divergence of the exact attention distribution from the
                  perturbed one, in nats;
``mass_exact``    attention mass the exact model puts on the quantised part of
                  the context;
``mass_change``   how much the candidate changes that mass.  Positive: attention
                  is drawn *towards* the quantised tokens - the softmax of
                  scores with zero-mean noise gains mass.  Negative: attention
                  recedes to the tokens that are read exactly;
``score_noise``   variance of the score error across the quantised keys,
                  relative to the variance of the scores themselves;
``output_error``  squared change of the layer's attention output in the
                  residual stream, relative to its squared norm;
``output_error_same_weights``
                  the same with the attention weights of the exact model, i.e.
                  the part that comes from reading changed values alone.

Output: ``results/attention_shift_<model>.csv``.

Example::

    python experiments/attention_shift.py --model models/DeepSeek-V2-Lite
"""

from __future__ import annotations

import argparse

import torch

from mlakv.data.text import token_windows, tokenized_articles
from mlakv.model.basis import hadamard_rotation, latent_moments
from mlakv.quant.candidates import content_codec, one_scale_per_token
from mlakv.utils.run import RESULTS, load_model, model_tag, write_rows

DEFAULT = ["rise4.g512", "tread4.g512", "rise4.g512.eq", "rise4.g512.had", "rise4.g512.nhad", "affine4.g64",
           "rise2.g512", "tread2.g512", "rise2.g512.eq", "rise2.g512.had", "rise2.g512.nhad",
           "tread2.g512.had", "affine2.g64", "affine2.g64.nhad"]


@torch.no_grad()
def layer_projections(model, ids: torch.Tensor):
    """Queries and cache entries of every layer for one window, with exact attention throughout."""
    T = ids.shape[1]
    pos = torch.arange(T, device=ids.device).unsqueeze(0)
    x = model.embed_tokens(ids)
    for layer in model.layers:
        h = layer.input_layernorm(x)
        yield layer, layer.self_attn.project(h, pos, model.rope, max_pos=T - 1)
        x = layer.feed_forward(x + layer.self_attn.forward_reference(h, pos, model.rope), "auto")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--windows", type=int, default=4, help="test windows")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--first-query", type=int, default=1024, help="first query position that is looked at")
    ap.add_argument("--query-stride", type=int, default=16)
    ap.add_argument("--candidates", nargs="+", default=DEFAULT)
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--stat-windows", type=int, default=4, help="calibration windows for the channel statistics")
    ap.add_argument("--articles", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model, basis=False)  # the candidates name their own basis
    cfg = model.config
    L, d_c = cfg.num_hidden_layers, cfg.kv_lora_rank
    names = [one_scale_per_token(n, d_c) for n in args.candidates]
    device = model.device

    # Channel statistics for the equalised candidates, from the training split.
    train = tokenized_articles(tokenizer, "train", max_articles=args.articles)
    moments = latent_moments(model, token_windows(train, 2048, args.stat_windows, cfg.bos_token_id, seed=args.seed))
    rms = [m[0].sqrt().float().clamp(min=1e-6).to(device) for m in moments]
    rotations = [hadamard_rotation(d_c, args.seed + i).float().to(device) for i in range(L)]
    gains = [block.self_attn.kv_a_layernorm.weight.float() for block in model.layers]

    windows = token_windows(tokenized_articles(tokenizer, "test"), args.length, args.windows, cfg.bos_token_id)
    T = args.length
    q_pos = torch.arange(args.first_query, T, args.query_stride, device=device)  # [Q]
    k_pos = torch.arange(T, device=device)
    q_page, k_page = (q_pos // args.page_size).unsqueeze(1), (k_pos // args.page_size).unsqueeze(0)
    visible = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [Q, T]
    quantised = visible & (k_page < q_page - args.recent_pages) & (k_page >= args.sink_pages)
    vis, qz = visible.unsqueeze(1), quantised.unsqueeze(1)  # broadcast over heads
    neg = torch.finfo(torch.float32).min

    sums: dict[tuple[int, str], torch.Tensor] = {}
    for window in windows:
        ids = window.unsqueeze(0).to(device)
        for i, (layer, proj) in enumerate(layer_projections(model, ids)):
            attn = layer.self_attn
            q_c, q_r = proj.q_c[0, q_pos].float(), proj.q_r[0, q_pos].float()  # [Q, H, d]
            c, k_r = proj.c[0].float(), proj.k_r[0].float()  # [T, d]
            rope_scores = torch.einsum("qhd,kd->qhk", q_r, k_r)
            scores = (torch.einsum("qhd,kd->qhk", q_c, c) + rope_scores).masked_fill(~vis, neg)
            p = torch.softmax(scores, -1)
            out = attn.output(torch.einsum("qhk,kd->qhd", p, c).unsqueeze(0))[0].float()  # [Q, D]
            mass = (p * qz).sum(-1)  # [Q, H]
            # Spread of the scores over the quantised keys (masked entries are excluded before squaring).
            inside = torch.where(qz, scores, torch.zeros_like(scores))
            centre = inside.sum(-1, keepdim=True) / qz.sum(-1, keepdim=True)
            spread = torch.where(qz, scores - centre, torch.zeros_like(scores)).pow(2).sum(-1)
            for name in names:
                c_hat = content_codec(name, rms[i], rotations[i], gains[i]).qdq(c).float()
                err = torch.einsum("qhd,kd->qhk", q_c, c_hat - c) * qz  # score error, zero on exact keys
                p2 = torch.softmax((scores + err).masked_fill(~vis, neg), -1)
                kl = (p * (p.clamp_min(1e-30).log() - p2.clamp_min(1e-30).log())).sum(-1)  # [Q, H]
                change = (p2 * qz).sum(-1) - mass
                centred = (err - err.sum(-1, keepdim=True) / qz.sum(-1, keepdim=True)) * qz
                noise = centred.pow(2).sum(-1) / spread.clamp(min=1e-20)
                # Values: quantised keys contribute what the cache reads back.
                weights_q, weights_e = p2 * qz, p2 * (~qz)
                o2 = torch.einsum("qhk,kd->qhd", weights_q, c_hat) + torch.einsum("qhk,kd->qhd", weights_e, c)
                out2 = attn.output(o2.unsqueeze(0))[0].float()
                norm = out.pow(2).sum(-1).mean()
                out_err = (out2 - out).pow(2).sum(-1).mean() / norm
                o3 = torch.einsum("qhk,kd->qhd", p * qz, c_hat) + torch.einsum("qhk,kd->qhd", p * (~qz), c)
                out_err_same = (attn.output(o3.unsqueeze(0))[0].float() - out).pow(2).sum(-1).mean() / norm
                stats = torch.stack([
                    kl.mean(), kl.mean(0).max(), mass.mean(), change.mean(),
                    change.mean(0)[change.mean(0).abs().argmax()], noise.mean(), out_err, out_err_same,
                ]).double().cpu()
                key = (i, name)
                sums[key] = stats if key not in sums else sums[key] + stats
        print(f"window done ({len(sums)} layer-candidate pairs)", flush=True)

    rows = []
    for (i, name), total in sorted(sums.items()):
        v = (total / len(windows)).tolist()
        rows.append({"layer": i, "candidate": name, "kl": v[0], "kl_worst_head": v[1], "mass_exact": v[2],
                     "mass_change": v[3], "mass_change_worst_head": v[4], "score_noise": v[5],
                     "output_error": v[6], "output_error_same_weights": v[7]})
    write_rows(RESULTS / f"attention_shift_{model_tag(args.model)}{args.tag}.csv", rows, vars(args))
    # Summary: the layer each candidate changes most (by its output error).
    print(f"{'candidate':18s} {'layer':>5s} {'kl':>8s} {'mass change':>12s} {'score noise':>12s} "
          f"{'output error':>13s} {'same weights':>13s}")
    for name in names:
        r = max((r for r in rows if r["candidate"] == name), key=lambda r: r["output_error"])
        print(f"{name:18s} {r['layer']:5d} {r['kl']:8.4f} {r['mass_change']:+12.4f} {r['score_noise']:12.4f} "
              f"{r['output_error']:13.4f} {r['output_error_same_weights']:13.4f}")


if __name__ == "__main__":
    main()
