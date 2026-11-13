"""Train the small MLA language model on the WikiText-103 training split.

The model (:func:`mlakv.config.small_mla_config`) has the cache structure of
DeepSeek-V2 at a size that trains on one 16-24 GB GPU.  It exists so that the
whole pipeline - calibration, allocation, serving experiment, figures - can be
reproduced without a 16-billion-parameter checkpoint.

Example::

    python scripts/train_small.py --tokenizer models/DeepSeek-V2-Lite --out models/mla-small

Writes ``config.json``, ``model.safetensors``, a copy of ``tokenizer.json`` and
``train_log.csv`` (step, learning rate, training loss, validation perplexity).
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from pathlib import Path

import torch

from mlakv.config import small_mla_config
from mlakv.data.text import TextTokenizer, tokenized_articles
from mlakv.model.loader import save_checkpoint
from mlakv.model.train import lm_loss, lm_loss_backward
from mlakv.model.transformer import MLATransformer


def batches(stream: torch.Tensor, batch: int, length: int, steps: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        starts = torch.randint(0, stream.numel() - length, (batch,), generator=g)
        yield torch.stack([stream[s : s + length] for s in starts.tolist()])


@torch.no_grad()
def validation_ppl(model, stream: torch.Tensor, length: int, max_windows: int = 64) -> float:
    total, count = 0.0, 0
    for i, s in enumerate(range(0, stream.numel() - length, length)):
        if i >= max_windows:
            break
        ids = stream[s : s + length].unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total += lm_loss(model, ids).item() * (length - 1)  # one window: logits fit easily
        count += length - 1
    return math.exp(total / count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="directory with a tokenizer.json")
    ap.add_argument("--out", type=Path, default=Path("models/mla-small"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None, help="override the number of layers")
    ap.add_argument("--hidden", type=int, default=None, help="override the hidden size")
    ap.add_argument("--train-articles", type=int, default=None,
                    help="use only the first N training articles (quick trial runs)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = TextTokenizer(args.tokenizer)
    train = torch.cat(tokenized_articles(tokenizer, "train", args.train_articles))
    valid = torch.cat(tokenized_articles(tokenizer, "validation"))
    config = small_mla_config(vocab_size=tokenizer.vocab_size)
    if args.layers:
        config.num_hidden_layers = args.layers
    if args.hidden:
        config.hidden_size, config.intermediate_size = args.hidden, int(2.75 * args.hidden)
    model = MLATransformer(config, device="cuda").train()
    for p in model.parameters():
        if p.ndim > 1:
            torch.nn.init.normal_(p, std=0.02)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params / 1e6:.1f} M parameters, {train.numel() / 1e6:.1f} M training tokens")

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train_log.csv").open("w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "lr", "train_loss", "valid_ppl", "elapsed_s"])
    t0 = time.time()
    running = 0.0
    for step, ids in enumerate(batches(train, args.batch, args.length, args.steps, args.seed)):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = lm_loss_backward(model, ids.cuda())  # forward + backward, chunked output layer
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            model.eval()
            ppl = validation_ppl(model, valid, args.length)
            model.train()
            writer.writerow([step + 1, lr_at(step), running / args.eval_every, ppl, time.time() - t0])
            log.flush()
            print(f"step {step + 1:6d}  loss {running / args.eval_every:.3f}  valid ppl {ppl:8.2f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            running = 0.0
    log.close()
    model.eval().requires_grad_(False)
    save_checkpoint(model.to(torch.bfloat16), args.out)
    shutil.copy(Path(args.tokenizer) / "tokenizer.json", args.out / "tokenizer.json")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
