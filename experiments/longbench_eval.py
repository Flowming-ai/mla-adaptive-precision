"""LongBench-E accuracy by context-length bucket under different cache configurations.

Generation goes through the reference cache (exact prefill of the prompt, then
greedy decoding through the stored representation, see
:mod:`mlakv.eval.generate`).  Outputs:

* ``results/longbench_<model>_g<G>.csv``        one row per configuration, task and bucket
* ``results/longbench_<model>_g<G>_preds.jsonl``  every prediction (for the failure analysis)

Example::

    python experiments/longbench_eval.py --model models/DeepSeek-V2-Lite-Chat \
        --per-bucket 20 --configs bf16 C4R8 C2R4 snapmla quantmla-rtn-C4R4
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.data import longbench
from mlakv.eval.configs import build_configs
from mlakv.eval.generate import greedy_generate
from mlakv.policy.plan import SensitivityTable
from mlakv.utils.run import RESULTS, geometry_of, load_model, model_tag, write_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sensitivity", default=None)
    ap.add_argument("--tasks", nargs="+", default=list(longbench.TASKS))
    ap.add_argument("--per-bucket", type=int, default=20, help="samples per task and length bucket")
    ap.add_argument("--max-prompt-tokens", type=int, default=30000)
    ap.add_argument("--configs", nargs="+",
                    default=["bf16", "C8R16", "C8R8", "C4R8", "C4R4", "C2R4", "snapmla",
                             "quantmla-rtn-C4R4", "quantmla-rtn-C2R4"])
    ap.add_argument("--content-group", type=int, default=64,
                    help="content coordinates per scale; 0 = one scale per token")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    cfg = model.config
    geometry = geometry_of(cfg, args.content_group)
    table = SensitivityTable.load(args.sensitivity) if args.sensitivity else None
    configs = build_configs(cfg.num_hidden_layers, geometry, table, recent_pages=args.recent_pages,
                            page_size=args.page_size, names=args.configs)
    newline_ids = set(tokenizer.encode("\n"))  # first-line tasks stop at a line break

    samples = []
    for task in args.tasks:
        samples += longbench.stratified_subset(longbench.load_task(task), args.per_bucket, args.seed)
    encoded = [longbench.build_input_ids(s, tokenizer, args.max_prompt_tokens) for s in samples]
    print(f"{len(samples)} samples, prompt lengths {min(map(len, encoded))}..{max(map(len, encoded))} tokens")

    tag = f"{model_tag(args.model)}_g{args.content_group}{args.tag}"
    scores: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    with (RESULTS / f"longbench_{tag}_preds.jsonl").open("w") as preds:
        for name, config in configs.items():
            t0 = time.time()
            cache = ReferenceCache(cfg, page_size=args.page_size, device=model.device,
                                   dtype=torch.bfloat16, content_group=geometry.content_group)
            rule = config.make_rule(cache)
            for sample, ids in zip(samples, encoded):
                stop = newline_ids if sample.task in longbench.FIRST_LINE_ONLY else ()
                out = greedy_generate(model, cache, rule, ids, longbench.max_new_tokens(sample.task),
                                      eos_token_id=cfg.eos_token_id, stop_ids=stop)
                text = tokenizer.decode(out)
                value = longbench.score(sample, text)
                scores[(name, sample.task, sample.bucket)].append(value)
                preds.write(json.dumps({"config": name, "task": sample.task, "index": sample.index,
                                        "bucket": sample.bucket, "prompt_tokens": len(ids),
                                        "prediction": text, "answers": sample.answers,
                                        "score": value}) + "\n")
            mean = sum(v for (n, _, _), vs in scores.items() if n == name for v in vs) / len(samples)
            print(f"{name:28s} mean score {100 * mean:6.2f}   ({time.time() - t0:.0f} s)", flush=True)

    rows = [
        {"config": name, "task": task, "bucket": bucket, "n": len(vs), "score": 100 * sum(vs) / len(vs),
         "bytes_per_token": configs[name].bytes_per_token}
        for (name, task, bucket), vs in sorted(scores.items())
    ]
    write_rows(RESULTS / f"longbench_{tag}.csv", rows, vars(args))


if __name__ == "__main__":
    main()
