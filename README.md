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
* **Calibration and allocation.** Measured loss increase per layer, cache path
  and bit width, taken against a *null read* that carries the numerical noise
  of the bfloat16 model without quantising anything, and pooled over the layers
  where the layers do not differ detectably (a table of noisy entries read one
  by one produces worse plans than no table). The exact static allocation for a
  byte budget; a nested *demotion ladder* for online use in which the content
  latent and the RoPE key have separate budgets.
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
make test          # 151 tests (GPU tests are skipped without CUDA)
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

**The storage format decides everything else** (DeepSeek-V2-Lite, released
weights, WikiText-103 test; `results/codec_study_*.csv`,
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

**Read latency of the cache kernels** (one layer, widths of DeepSeek-V2-Lite;
`results/kernel_latency_*.csv`).

![Read latency on two GPUs](figures/kernel_latency_gpus.png)

On the RTX 5060 Ti the exact kernel moves 360 GB/s, 80% of the memory bandwidth
of the card, and pages with fewer bytes are read faster once the batch holds
about 32,000 cached tokens or more: 1.6 times faster at one million tokens
(2.07 ms versus 3.35 ms). On the H200 the exact kernel is the fastest at every
size up to four million cached tokens (2.43 ms versus 2.79 and 3.32 ms for 8-
and 4-bit pages): it moves 2.0 TB/s, 41% of the memory bandwidth, so the read
is not bound by memory traffic there, and the benefit of low precision is
memory, not speed. A full decode step of DeepSeek-V2-Lite on the H200 takes 25
to 27 ms and is dominated by the host (`results/e2e_decode_*.csv`, profiler
traces in `results/traces/`).

**Cost of in-place demotion** (`results/conversion_cost_*.csv`). Demoting one
layer of eight 16K-token sequences (2,040 pages) takes 1.7 to 2.3 ms on the
H200 and 1.5 to 2.8 ms on the RTX 5060 Ti; the GPU kernel accounts for 0.07 to
0.5 ms of it, the rest is host-side bookkeeping.

## Licence

MIT for the code in this repository. Files under `third_party/` keep their own
licences (`third_party/README.md`). Model weights and datasets are not
redistributed.
