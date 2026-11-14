"""Perplexity of fixed cache configurations on the WikiText-103 test split.

For every configuration of :mod:`mlakv.eval.configs` the script reports the
loss increase over the exact cache on the same tokens (with its standard
error), overall and per context-length bucket, and the bytes a cached token
occupies.  Output: ``results/static_quality_<model>_g<G>.csv``.

Example::

    python experiments/static_quality.py --model models/DeepSeek-V2-Lite \
        --sensitivity results/sensitivity_deepseek-v2-lite_g64.json
"""

from __future__ import annotations

import argparse
import time
import traceback

from mlakv.data.text import token_windows, tokenized_articles
from mlakv.eval.configs import build_configs
from mlakv.eval.ppl import compare, window_losses
from mlakv.policy.plan import ESTIMATORS, SensitivityTable
from mlakv.utils.run import (
    RESULTS,
    check_same_basis,
    geometry_of,
    load_model,
    model_tag,
    write_rows,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sensitivity", default=None, help="table for the layer-wise plans")
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--windows", type=int, default=None, help="number of windows (default: all)")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--content-group", type=int, default=64,
                    help="content coordinates per scale; 0 = one scale per token")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--estimator", default="profile", choices=ESTIMATORS,
                    help="how the layer-wise plans read the sensitivity table")
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--configs", nargs="+", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    cfg = model.config
    geometry = geometry_of(cfg, args.content_group)
    table = SensitivityTable.load(args.sensitivity) if args.sensitivity else None
    check_same_basis(table, model)
    configs = build_configs(cfg.num_hidden_layers, geometry, table, recent_pages=args.recent_pages,
                            sink_pages=args.sink_pages, page_size=args.page_size,
                            names=args.configs, estimator=args.estimator, bases=model.latent_basis,
                            gains=[b.self_attn.kv_a_layernorm.weight for b in model.layers])
    docs = tokenized_articles(tokenizer, args.split)
    windows = token_windows(docs, args.length, args.windows, cfg.bos_token_id)
    skip = (args.recent_pages + 1) * args.page_size
    edges = [e for e in (512, 1024, 2048, 4096, 8192, 16384) if e < args.length]

    base = window_losses(model, windows)
    full = configs["bf16"].bytes_per_token if "bf16" in configs else cfg.num_hidden_layers * cfg.latent_dim * 2
    tag = f"{model_tag(args.model)}_g{geometry.content_group}{args.tag}"
    meta = {**vars(args), "windows_used": len(windows), "skip_first": skip}
    rows = []
    for name, config in configs.items():
        t0 = time.time()
        row = {"config": name, "family": config.family, "bytes_per_token": config.bytes_per_token,
               "compression": full / config.bytes_per_token}
        try:
            losses = base if config.read_spec is None else window_losses(model, windows, config.read_spec)
            row.update(compare(base, losses, skip_first=skip, bucket_edges=edges))
        except Exception as error:  # noqa: BLE001  one failing configuration must not lose the others
            traceback.print_exc()
            row["error"] = repr(error)
            rows.append(row)
            continue
        if config.plan is not None:
            row["plan"] = config.plan.label()
        rows.append(row)
        print(f"{name:28s} {config.bytes_per_token:8.0f} B/tok  ppl {row['ppl']:8.4f}  "
              f"dnll {row['dnll']:+.5f} +- {row['dnll_se']:.5f}   ({time.time() - t0:.0f} s)", flush=True)
        write_rows(RESULTS / f"static_quality_{tag}.csv", rows, meta)  # rewritten after every configuration
    write_rows(RESULTS / f"static_quality_{tag}.csv", rows, meta)
    failed = [row["config"] for row in rows if row.get("error")]
    if failed:
        raise SystemExit(f"{len(failed)} configurations failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
