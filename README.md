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
* **Nested codes.** 8-, 4- and 2-bit mid-rise codes whose lower precisions are
  bit-prefixes of the higher ones. Lowering a stored page is a bit shift, and
  the result is identical to quantising the original values directly.
* **A paged mixed-precision GPU cache.** One byte arena, a buddy allocator with
  a byte budget, pages that are demoted *in place* and return the tail of their
  block; a demotion needs no free memory.
* **Triton kernels** that read any mixture of 16/8/4/2-bit pages
  (de-quantisation in registers, scale folding, split-and-merge softmax) and
  convert pages. They run on any CUDA GPU.
* **Calibration and allocation.** Measured loss increase per layer, cache path
  and bit width; the exact static allocation for a byte budget; a nested
  *demotion ladder* for online use in which the content latent and the RoPE key
  have separate budgets.
* **An online controller and a serving engine** with admission, pre-emption and
  a measured clock, to compare precision policies under a fluctuating budget by
  tail latency and next-token loss.
* **Baselines**: the exact cache with pre-emption, uniform precisions, static
  sensitivity allocation, the cache format of SnapMLA, the quantiser and
  protection policy of QuantMLA.

`docs/DESIGN.md` explains the design, `docs/NOVELTY.md` compares it with the
closest work, `docs/THIRD_PARTY.md` lists every external source and what was
changed, `docs/FILES.md` describes every file.

## Installation

```bash
git clone https://github.com/Flowming-ai/mla-adaptive-precision.git
cd mla-adaptive-precision
uv sync
make test          # 115 tests (GPU tests are skipped without CUDA)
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
make figures       # every figure from the raw CSV files in results/
```

`docs/REPRODUCE.md` lists the command for every experiment, the data splits and
the hardware. In short:

```bash
python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite   # pinned revision, SHA-256 checked
python scripts/check_checkpoint.py models/DeepSeek-V2-Lite        # checkpoint matches the model definition
python scripts/prepare_data.py --tokenizer models/DeepSeek-V2-Lite  # WikiText-103 and LongBench
bash scripts/slurm/main.sh                                        # all main experiments, stage by stage
```

The pipelines in `scripts/slurm/` are plain shell scripts; under Slurm they are
submitted with `scripts/slurm/submit_wrapper.sh`. Every stage has its own log,
a finished stage is not repeated when a job is resubmitted, and the long
experiments continue from the runs they already finished.

## Results

Raw data: `results/`. Figures: `figures/`.

**Read latency of the cache kernels** (one layer, widths of DeepSeek-V2-Lite,
RTX 5060 Ti; `results/kernel_latency_rtx5060ti_*.csv`).

![Read latency](figures/kernel_latency_rtx5060ti.png)

With one scale per token the 4-bit cache is read faster than the exact cache
once the batch holds about 32,000 cached tokens or more, and 1.6 times faster
at one million tokens (2.07 ms versus 3.35 ms for 32 sequences of 32K tokens).
Below the crossover the exact cache is faster, because a mixed-precision read
needs one more kernel launch. With eight scales per token (groups of 64
coordinates) the product with the scale has to be formed element by element and
the low-precision reads are not faster than the exact read on this GPU.

**Cost of in-place demotion** (`results/conversion_cost_rtx5060ti.csv`).
Demoting one layer of eight 16K-token sequences (2,040 pages) takes 1.5 to
2.8 ms, of which 0.1 to 0.5 ms are the GPU kernel (220 to 300 GiB/s for the
content latent) and the rest is host-side bookkeeping. The total equals 3.0 to
5.3 decode reads of that layer.

## Licence

MIT for the code in this repository. Files under `third_party/` keep their own
licences (`third_party/README.md`). Model weights and datasets are not
redistributed.
