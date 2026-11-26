# Adaptive precision for the MLA latent KV cache

Course project for COSC 738 (High-Performance Computing), Fall 2026, project 01.

Multi-head Latent Attention (MLA, DeepSeek-V2) caches 576 numbers per token and
layer instead of the 5,120 of per-head keys and values. This repository
quantises that latent cache and, unlike existing MLA quantisers, **changes the
precision of tokens that are already cached while the model is serving**, so
that the cache follows a memory budget that moves over time.

What is implemented:

* **A model with a true latent cache.** A re-implementation of the DeepSeek-V2
  architecture whose attention reads only the content latent and the RoPE key
  (absorbed form). It reproduces the Hugging Face reference: bit-identical
  logits when the reference's float32 intermediate steps are repeated.
* **Nested codes.** 8-, 4- and 2-bit codes with one scale per token whose
  lower precisions are functions of the higher ones (a bit shift for the
  mid-rise rule, an integer division for the mid-tread rule). Lowering a stored
  page needs neither the original values nor a new scale, and the result is
  identical to quantising the original values directly.
* **A latent basis.** The cache holds the content latent and the rotated RoPE
  key after a fixed randomised Hadamard rotation; the inverse is folded into
  the model, so a read costs what it cost before. Without it, nested codes with
  one scale per token do not survive the latents of a real model (see Results).
* **A paged mixed-precision GPU cache.** One byte arena, a buddy allocator with
  a byte budget, pages that are demoted *in place* and return the tail of their
  block; a demotion needs no free memory, and the arena is compacted when the
  returned tails leave no whole block for a new page.
* **Triton kernels** that read any mixture of 16/8/4/2-bit pages
  (de-quantisation in registers, scale folding, split-and-merge softmax) and
  convert pages. They run on any CUDA GPU.
* **Calibration and allocation.** Loss increases are measured against a *null
  read* that carries the numerical noise of the bfloat16 model without
  quantising anything: per cache path and bit width for all layers at once,
  and per layer at 2 bits, pooled over layers that do not differ detectably (a
  table of noisy entries read one by one produces worse plans than no table).
  The exact static allocation for a byte budget; a nested *demotion ladder* for
  online use in which the content latent and the RoPE key have separate
  budgets.
* **An online controller and a serving engine** with admission, pre-emption and
  a measured clock, to compare precision policies under a fluctuating budget by
  tail latency and next-token loss.
* **Baselines**: the exact cache with pre-emption, uniform precisions, static
  sensitivity allocation, the cache format of SnapMLA, the quantiser and
  protection policy of QuantMLA with and without the fixed Hadamard rotations
  of its QuaRot adaptation.

`docs/DESIGN.md` explains the design, `docs/NOVELTY.md` compares it with the
closest work, `docs/THIRD_PARTY.md` lists every external source and what was
changed, `docs/FILES.md` describes every file.

## Installation

```bash
git clone https://github.com/Flowming-ai/mla-adaptive-precision.git
cd mla-adaptive-precision
uv sync
make test          # 155 tests (GPU tests are skipped without CUDA)
```

Python 3.12, PyTorch 2.11 (CUDA 12.8 build), Triton 3.6; all versions are locked
in `uv.lock`. The same environment was used on both GPUs of this project
(NVIDIA H200 and RTX 5060 Ti).

## Quick start

```python
import torch
from mlakv.cache.arena import ArenaCache
from mlakv.model.loader import load_checkpoint

model = load_checkpoint("models/DeepSeek-V2-Lite")            # bfloat16, on the GPU
# (mlakv.utils.run.load_model also applies the latent basis stored with the checkpoint)
cache = ArenaCache(model.config, capacity_bytes=8 << 30, content_group=512)
cache.add_sequence(0, capacity=8192)
cache.set_active([0])

ids = torch.randint(0, 100000, (1, 4096), device="cuda")
logits = model.step(ids, torch.arange(4096, device="cuda")[None], cache)   # prefill

# store the first 60 pages of every layer with 4-bit content and 8-bit RoPE keys
pages = [(0, p) for p in range(60)]
for layer in range(model.config.num_hidden_layers):
    cache.demote(layer, "c", pages, to_bits=4)
    cache.demote(layer, "r", pages, to_bits=8)
print(cache.bytes_used())                                     # bytes actually held

nxt = model.step(ids[:, :1], torch.tensor([[4096]], device="cuda"), cache)  # decode step
```

## Reproducing the figures and experiments

```bash
make figures       # every figure and table from the raw CSV files in results/
```

`docs/REPRODUCE.md` lists the command for every experiment, the data splits and
the hardware. In short:

```bash
python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite   # pinned revision, SHA-256 checked
python scripts/check_checkpoint.py models/DeepSeek-V2-Lite        # checkpoint matches the model definition
python scripts/prepare_data.py --tokenizer models/DeepSeek-V2-Lite  # WikiText-103 and LongBench
python scripts/fit_basis.py --model models/DeepSeek-V2-Lite       # latent basis, stored with the checkpoint
bash scripts/slurm/main.sh                                        # all main experiments, stage by stage
```

The pipelines in `scripts/slurm/` are plain shell scripts; under Slurm they are
submitted with `scripts/slurm/submit_wrapper.sh`. Every stage has its own log,
a finished stage is not repeated when a job is resubmitted, and the long
experiments continue from the runs they already finished.

## Results

Raw data: `results/`. Figures: `figures/`. Tables of the report: `paper/tables/`.
All numbers below are for DeepSeek-V2-Lite with the released weights unless the
small model is named; losses are next-token losses in nats per token on the
WikiText-103 test split, as increases over the exact cache.

**1. The storage format decides everything else** (`results/codec_study_*.csv`,
`results/attention_shift_*.csv`).

![Storage formats](figures/codec_study_deepseek-v2-lite.png)

The content latents are dominated by a few channels (the largest coordinate of
a token is 5 to 13 times its root-mean-square value). A nested code with one
scale per token then loses 0.34 nats at 4 bits. After a Hadamard rotation the
same code loses 0.0007 nats at 4 bits and 0.010 at 2 bits - less at 2 bits than
the quantiser of QuantMLA, which stores eight scales and zero points per latent
(0.015), with 10% fewer bytes. For the RoPE key the rotation lowers the loss of
4-bit codes from 0.019 to 0.002. Panel (b) shows the mechanism in the most
affected layer: without the rotation the code moves attention onto the
quantised tokens and changes the output of the layer by far more than its own
norm. `docs/DESIGN.md`, Section 3.2, has the full comparison.

**2. Fixed formats** (`results/static_quality_*.csv`).

| Cache format (content / RoPE key) | bytes per token | ratio | loss increase |
|---|---|---|---|
| exact (bfloat16) | 31,104 | 1.00 | - |
| null read: the same values, sums in another order | 31,104 | 1.00 | -0.0003 +- 0.0001 |
| nested 8 / 8 bits | 15,660 | 1.99 | -0.0001 +- 0.0001 |
| nested 4 / 4 bits | 7,884 | 3.95 | +0.0017 +- 0.0002 |
| nested 2 / 4 bits | 4,428 | 7.02 | +0.0114 +- 0.0004 |
| nested 2 / 2 bits | 3,996 | 7.78 | +0.218 +- 0.002 |
| SnapMLA format (FP8 / bfloat16) | 17,334 | 1.79 | -0.0002 +- 0.0001 |
| QuantMLA quantiser (RTN) 4 / 4 | 8,559 | 3.63 | +0.0067 +- 0.0004 |
| QuantMLA's QuaRot baseline 4 / 4 | 8,559 | 3.63 | +0.0027 +- 0.0002 |
| QuantMLA quantiser (RTN) 2 / 4 | 5,103 | 6.10 | +0.0246 +- 0.0007 |
| QuantMLA's QuaRot baseline 2 / 4 | 5,103 | 6.10 | +0.0493 +- 0.0009 |

The second row is the resolution of the table. The model computes in bfloat16,
and a read that changes no value but the order of the attention sums already
changes the loss of 98% of the tokens (0.03 nats per token on average);
differences of about 0.0003 nats and below mean nothing. QuantMLA's learned
transformations are not public and not part of these rows. Ablations in the
same files: without the rotation the 4 / 4 plan loses 0.38 nats (0.027 with
eight scales per token); with eight scales per token and the rotation, the
2 / 4 plan loses 0.0070 instead of 0.0114 for 8.5% more bytes; the mid-tread
rule is worse than mid-rise once the latents are rotated (0.019 at 2 / 4);
without the protected window the 4 / 4 plan loses 0.0048 instead of 0.0017.

**3. Calibration against noise, and the demotion ladder**
(`results/sensitivity_*.json`, `estimates_*.csv`, `estimator_check_*.csv`).

![Three ladders and the estimates behind ours](figures/static_quality_deepseek-v2-lite_g512.png)

Of the 162 entries of the sensitivity table, 115 are smaller than two of their
standard errors. A ladder built from the entries one by one is worse than a
ladder that ignores the table at every cache size down to 22% of the exact
cache (orange against grey in panel a): of many layers that do not differ, it
picks those whose errors were negative. Our estimates take *how much* a width
costs from one run with all layers lowered, and *where* from the 2-bit entries
only, pooled over layers that do not differ detectably (panel b). The ladder
built from them stays within the resolution of the ladder without
sensitivities down to 28% of the exact cache and loses 15 to 42% less between
25% and 16% (0.0023 against 0.0039 nats at 22%, 0.0056 against 0.0096 at the
size of the 2 / 8 plan). What differs at every width is the two paths: per
byte saved, the last step of the RoPE key costs about a hundred times as much
as the last step of the content latent, and a ladder that lowers both paths of
a layer together loses 0.145 nats where the calibrated one loses 0.0056. How
the table is read was chosen on held-out windows of the training split, not on
the test split (`docs/DESIGN.md`, Section 6.1).

**4. Read latency of the cache kernels** (one layer, widths of DeepSeek-V2-Lite;
`results/kernel_latency_*.csv`).

![Read latency on two GPUs](figures/kernel_latency_gpus.png)

On the RTX 5060 Ti the exact kernel moves up to 398 GB/s (89% of the card's
448 GB/s GDDR7 bandwidth), and pages with fewer bytes are read faster once the
batch holds 32,000 cached tokens or more: up to 2.6 times faster at one million
tokens (1.27 ms for 2/4-bit and 1.36 ms for 4/8-bit versus 3.32 ms exact). On
the H200 the exact kernel moves 3.67 TB/s end-to-end (4.11 TB/s kernel-alone,
86% of the 4.8 TB/s HBM3e peak, 2.1 times faster than cuBLAS `torch-dense`)
after eliminating 118 register spills via `HAS_TAIL=False` and `BLOCK=64` with
4 warps; replacing `int32` casts with IEEE-754 FP16 magic-bias bitcasts cuts
PTX `cvt` instructions 4 to 6 times and speeds up low-bit reads up to 2.0 times
(1.72 ms vs 3.39 ms at four million tokens), yet low-bit reads remain 1.3 to
1.5 times slower than exact (1.72–1.94 ms vs 1.32 ms) because the H200's 3.8
times lower SIMT-to-bandwidth ratio makes in-register integer unpacking
SIMT-bound (cutting bytes 3.5 times from 8/8 to 2/4 lowers latency by only
11%). On the H200, low precision therefore buys memory, not speed. Fusing
`RMSNorm`, `apply_rope` and absorbed `bmm` cuts decode launches from 2,347 to
1,529 per step and lowers a full DeepSeek-V2-Lite decode step to 23.0–25.3 ms
for 8–16 sequences (`results/e2e_decode_*.csv`, profiler traces in
`results/traces/`), where MoE weight traffic (8.98 ms) and remaining eager
launches still dominate.

**5. Cost of in-place demotion** (`results/conversion_cost_*.csv`). Demoting one
layer of eight 16K-token sequences (2,040 pages) takes 0.98 to 1.70 ms on the
H200 (kernel: 0.04 to 0.16 ms) and 0.77 to 1.75 ms on the RTX 5060 Ti (kernel:
0.04 to 0.50 ms), 1.4 to 2.6 times faster than the unoptimised implementation
after batching buddy shrinks, merging H2D transfers and moving conversion
kernels to single-pass coalesced `tl.split` loads; host bookkeeping still
accounts for most of the wall time.

**6. Serving under a changing budget** (`results/serving_*.csv`; 200 requests
per run, prompts of 2,048 to 8,192 tokens, 128 generated tokens each; the
budget alternates between a level that holds a full batch in bfloat16 and a
fraction of it; means over 6 seeds for the dips to 35% and 2 for the dips to 20%).

| Policy | budget dips to 35%: time to first token (p95) | pre-emptions per run | loss increase | dips to 20%: time to first token (p95) | pre-emptions per run | loss increase |
|---|---|---|---|---|---|---|
| exact cache, pre-emption | 18.1 s | 20.8 | - | 119.5 s | 61 | - |
| static 4 / 4 | 5.2 s | 0.2 | +0.0017 | 14.8 s | 17 | +0.0012 |
| static 2 / 4 | 4.0 s | 0 | +0.0105 | 7.3 s | 1.0 | +0.0110 |
| adaptive, floor 4 / 4 | 4.7 s | 0.2 | +0.0005 | 12.3 s | 12 | +0.0010 |
| adaptive, floor 2 / 4 | 3.9 s | 0 | +0.0010 | 6.5 s | 0.5 | +0.0040 |

The adaptive cache has the latency of the cache that is held at its floor and
a fraction of its loss, because pages are lowered only while and as far as the
budget requires. What the mechanism costs is in the same files: decode steps
of the adaptive cache are about 9% slower on the H200 (quantised pages are not
read faster there, see 4.), the controller with all conversions takes 0.23% of
the run time, and compaction 0.55 s per run of 259 s. A ladder that lowers both
paths of a layer together loses 0.0138 nats (no separate budget for the RoPE
key). Other traces (budget held at the low level, random walk, no pressure)
and other depths of the dips are in `results/serving_*_{tight,walk,constant}.csv`
and `results/serving_*_dips_low*.csv`.


**7. LongBench-E** (DeepSeek-V2-Lite-Chat, 313 samples, greedy decoding through
the cache; `results/longbench_*.csv`, predictions in `*_preds.jsonl`). Scores
are compared sample by sample with the exact cache, because a mean over 313
answers has a standard error of about two points.

| Cache format | ratio | mean score | difference to exact |
|---|---|---|---|
| exact | 1.00 | 51.9 | - |
| nested 8 / 8 | 1.99 | 51.8 | -0.1 +- 0.3 |
| nested 4 / 8 | 3.56 | 52.6 | +0.7 +- 0.6 |
| nested 4 / 4 | 3.95 | 49.7 | -2.2 +- 1.0 |
| ladder at the size of 4 / 4 | 3.95 | 51.6 | -0.4 +- 0.8 |
| nested 2 / 4 | 7.02 | 50.3 | -1.7 +- 1.1 |
| SnapMLA format | 1.79 | 51.3 | -0.7 +- 0.5 |
| QuantMLA quantiser (RTN) 4 / 4 | 3.63 | 50.6 | -1.4 +- 0.9 |
| QuantMLA quantiser (RTN) 2 / 4 | 6.10 | 49.7 | -2.2 +- 1.2 |

No format is further than 2.3 standard errors from the exact cache. The one
pattern is the RoPE key: 4 / 8 and the ladder plan, which keeps 8-bit RoPE
keys, do not lose anything measurable, 4 / 4 loses two points.

**8. The small model** (89 M parameters, trained here; every step can be
repeated on a 16 GB GPU). One layer carries 86% of the 2-bit loss of the
content path. At the size of the 2 / 4 plan (6.2 times smaller than exact) the
uniform plan loses 0.021 nats, the ladder 0.0033, QuantMLA's quantiser 0.036.
Under the dip trace the exact cache pre-empts 15 times per run (time to first
token, 95th percentile: 2.3 s); the adaptive cache with a 2 / 4 floor does not
pre-empt (0.35 s) and loses 0.0006 nats, the static 2 / 4 cache 0.021, an
adaptive cache with a ladder that ignores the sensitivities 0.0034.

## Licence

MIT for the code in this repository. Files under `third_party/` keep their own
licences (`third_party/README.md`). Model weights and datasets are not
redistributed.
