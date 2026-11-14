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
import os
import time
from collections import defaultdict

import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.data import longbench
from mlakv.eval.configs import build_configs
from mlakv.eval.generate import greedy_generate
from mlakv.policy.plan import ESTIMATORS, SensitivityTable
from mlakv.utils.run import (
    RESULTS,
    check_same_basis,
    geometry_of,
    load_model,
    model_tag,
    write_rows,
)


def _json_or_none(line: str):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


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
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--estimator", default="profile", choices=ESTIMATORS,
                    help="how the layer-wise plans read the sensitivity table")
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore predictions of an earlier, interrupted run")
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
    newline_ids = set(tokenizer.encode("\n"))  # first-line tasks stop at a line break

    samples = []
    for task in args.tasks:
        samples += longbench.stratified_subset(longbench.load_task(task), args.per_bucket, args.seed)
    encoded = [longbench.build_input_ids(s, tokenizer, args.max_prompt_tokens) for s in samples]
    print(f"{len(samples)} samples, prompt lengths {min(map(len, encoded))}..{max(map(len, encoded))} tokens")

    tag = f"{model_tag(args.model)}_g{geometry.content_group}{args.tag}"
    preds_path = RESULTS / f"longbench_{tag}_preds.jsonl"
    RESULTS.mkdir(parents=True, exist_ok=True)

    # The run is resumable: every prediction is appended to the predictions file
    # as soon as it exists, and a later run with the same settings skips what is
    # already there.  The first line of the file records the settings that
    # determine every prediction; if they differ, the file is started afresh.
    # A prediction of a configuration that is a precision plan also records the
    # plan and is reused only for the same plan: the layer-wise plans depend on
    # the sensitivity table, the other configurations do not, and a new table
    # must not cost the predictions it has no part in.
    settings = {k: getattr(args, k) for k in (
        "model", "max_prompt_tokens", "content_group", "recent_pages",
        "sink_pages", "page_size", "seed", "per_bucket")}
    settings["latent_basis"] = model.latent_basis_meta
    settings["codes"] = "tread" if geometry.tread else "rise"
    plans = {name: config.plan.label() if config.plan is not None else None for name, config in configs.items()}
    done: dict[tuple[str, str, int], dict] = {}
    others: list[dict] = []  # predictions of configurations this run was not asked for: kept in the file
    if preds_path.exists() and not args.fresh:
        lines = preds_path.read_text().splitlines()
        header = _json_or_none(lines[0]) if lines else None
        if header == {"settings": settings}:
            for line in lines[1:]:
                record = _json_or_none(line)  # None: a line cut off when the job was killed
                if record is None:
                    continue
                if record["config"] not in plans:
                    others.append(record)
                elif record.get("plan") == plans[record["config"]]:
                    done[(record["config"], record["task"], record["index"])] = record
            print(f"resuming: {len(done)} predictions found in {preds_path.name}")
    # Consolidate what is kept into a fresh file (renamed into place, so an
    # interruption at this point loses nothing), then append to it.
    tmp = preds_path.with_name(preds_path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps({"settings": settings}) + "\n")
        for record in [*others, *done.values()]:
            f.write(json.dumps(record) + "\n")
    os.replace(tmp, preds_path)
    with preds_path.open("a") as preds:
        for name, config in configs.items():
            t0 = time.time()
            cache = ReferenceCache(cfg, page_size=args.page_size, device=model.device,
                                   dtype=torch.bfloat16, content_group=geometry.content_group)
            rule = config.make_rule(cache)
            for sample, ids in zip(samples, encoded):
                key = (name, sample.task, sample.index)
                if key in done:
                    continue
                stop = newline_ids if sample.task in longbench.FIRST_LINE_ONLY else ()
                out = greedy_generate(model, cache, rule, ids, longbench.max_new_tokens(sample.task),
                                      eos_token_id=cfg.eos_token_id, stop_ids=stop)
                text = tokenizer.decode(out)
                done[key] = {"config": name, "plan": plans[name], "task": sample.task, "index": sample.index,
                             "bucket": sample.bucket, "prompt_tokens": len(ids),
                             "prediction": text, "answers": sample.answers,
                             "score": longbench.score(sample, text)}
                preds.write(json.dumps(done[key]) + "\n")
                preds.flush()
            values = [done[(name, s.task, s.index)]["score"] for s in samples]
            print(f"{name:28s} mean score {100 * sum(values) / len(values):6.2f}   "
                  f"({time.time() - t0:.0f} s)", flush=True)

    scores: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for name in configs:
        for sample in samples:
            scores[(name, sample.task, sample.bucket)].append(done[(name, sample.task, sample.index)]["score"])
    rows = [
        {"config": name, "task": task, "bucket": bucket, "n": len(vs), "score": 100 * sum(vs) / len(vs),
         "bytes_per_token": configs[name].bytes_per_token}
        for (name, task, bucket), vs in sorted(scores.items())
    ]
    write_rows(RESULTS / f"longbench_{tag}.csv", rows, vars(args))


if __name__ == "__main__":
    main()
