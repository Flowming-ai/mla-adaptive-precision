# Novelty statement

**Claim.** This project studies *online* precision control of the MLA latent KV
cache under a memory budget that changes during serving. To our knowledge no
published method or repository changes the precision of already cached MLA
tokens at run time, and none gives the two cache paths of MLA separate budgets
on a per-layer basis. The table and notes below state what the closest works
do, taken from the full texts (line references are kept in the project notes).

## 1. Closest work

| Work | Cache | Precision decided | Budget | Changes stored tokens later? | Layer-wise | Two MLA paths | Native low-bit read kernel |
|---|---|---|---|---|---|---|---|
| **SnapMLA** (Zhang et al., arXiv:2602.10718; code: `meituan-longcat/SGLang-FluentLLM`) | MLA | fixed: FP8 content, bfloat16 RoPE | static | no | no | fixed split | yes, Hopper only |
| **QuantMLA** (Su et al., arXiv:2609.36760; code not released) | MLA | fixed: 4-bit or 2-bit content, 4-bit RoPE; per-token affine codes with 8 scales per latent; learned rotation + scaling fused into the weights; 4 sink + 128 recent tokens exact. Baselines in the paper: round-to-nearest, channel scaling (SmoothQuant), fixed Hadamard rotation (QuaRot) | static | no ("without additional quantization") | no | fixed split | yes, on FlashMLA (Hopper) |
| **FlashMLA** (DeepSeek; github.com/deepseek-ai/FlashMLA) | MLA | bfloat16 (FP8 content layout for V3.2) | - | no | no | - | bfloat16 kernel, Hopper/Blackwell data-centre |
| **KIVI** (Liu et al., ICML 2024) | standard | fixed 2 or 4 bit, recent window exact | static | once, when a token leaves the window | no | - | yes (A100) |
| **KVTuner** (Li et al., ICML 2025) | standard | per-layer key/value bit pairs by offline search | static | no | yes | - | reuses KIVI's kernel |
| **MultiAlloc** (Zhou et al., arXiv:2610.18642) | standard | per-layer bits + protected tokens by offline dynamic programme | static, fixed budget | no ("no online allocation") | yes | - | not stated |
| **ARKV** (Lei & Ilager, arXiv:2603.08727) | standard | per token: bfloat16 / FP8 / evicted, re-assigned every step | fixed per-layer token budget | yes (towards FP8 and eviction) | per-layer ratio | - | no (de-quantises, standard attention) |
| **Don't Waste Bits** (Haeri Boroujeni et al., arXiv:2604.04722) | standard | per token by a learned selector, when written | none explicit | no | no | - | not stated |
| **CacheGen** (Liu et al., SIGCOMM 2024) | standard | per chunk compression level by network bandwidth | bandwidth, not memory | no | 3 layer groups | - | no (decoded to full tensors) |
| **Elastic KV Cache** (Sivashanmugam, arXiv:2608.23658) | standard | no quantisation; resizes the KV pool at run time | dynamic pool size | - | - | - | - |
| **Matryoshka Quantization** (Nair et al., arXiv:2502.06786) | *weights* | nested int8/4/2 weights, trained | static per deployment | - | mix-and-match | - | - |
| **This project** | MLA | online, per layer and per path, along a calibrated nested ladder; nested codes with one scale per token in a rotated basis | **changes during serving** | **yes, in place, by truncating nested codes** | yes | **separately budgeted** | yes, Triton, any CUDA GPU |

## 2. What is new here, item by item

1. **Problem setting.** The memory budget is a function of time. Static methods
   (SnapMLA, QuantMLA, KVTuner, MultiAlloc) choose a configuration before
   serving; their answer to a shrinking budget is the engine's: queue or
   pre-empt and recompute. QuantMLA's own serving experiment shows the capacity
   effect of a *fixed* 4-bit cache (0 versus 32 pre-emptions); it does not vary
   the budget and never touches a stored token again.

2. **Nested codes make demotion a property of the format.** A mid-rise uniform
   code whose lower precisions are bit-prefixes of the higher ones lets the
   cache lower a stored page by shifting its codes in place. The result is
   bit-identical to direct quantisation at the lower precision (tested), so the
   stored value does not depend on the history of budget changes and the whole
   system can be evaluated exactly by simulation. Matryoshka Quantization uses
   nested integers for *weights* and names "elastic bit-widths on the fly" as
   future work; ARKV changes token states at run time but between bfloat16,
   FP8 and eviction on a standard cache without a native kernel.

   *What the nested format needs to work on a real model.* Rotating the latent
   before quantising it is not ours: QuantMLA learns a rotation and a scaling
   of the content latent and evaluates a fixed Hadamard rotation (its QuaRot
   adaptation) as a baseline, with a quantiser that keeps eight scales and
   zero points per latent. What we add is the observation that the rotation is
   what a *nested* code with a *single* scale per token needs, and why. On
   DeepSeek-V2-Lite such a code loses 0.34 nats at 4 bits in the reference
   basis and 0.0007 after a Hadamard rotation; at 2 bits it then loses less
   than QuantMLA's quantiser does in the reference basis (0.010 against 0.015
   nats, with 10% fewer bytes). The single scale is what the fast read kernel
   requires. A layer-by-layer analysis (`experiments/attention_shift.py`)
   shows that the damage in the reference basis does not come from the size of
   the error or from noisier attention scores but from the value path, and
   that a code with a zero level fails in the harmless direction. We also
   rotate after the gain of the RMSNorm instead of before it: this costs one
   small matrix product per cached token and gives a lower loss than the
   offline-fusible form (study candidates `had`, `nhad`, `eqhad`).

3. **A nested, per-layer, two-path allocation, calibrated against the noise
   of the model.** Static optima for different budgets are not reachable from
   one another by lowering precision only. The demotion ladder orders single
   steps by loss per byte on each item's convex hull; its plans are nested,
   coincide with the exact static optimum on convex curves, and treat the
   content latent and the RoPE key of every layer as separate items.

   *What it takes to calibrate such a ladder on a bfloat16 model.* The
   statistics are textbook (random-effects pooling, Cochran's test); the
   observations that make them necessary are ours. A read that changes no
   value but the order of the attention sums moves the loss of 98% of the
   tokens of DeepSeek-V2-Lite (0.03 nats per token on average), which sets a
   floor of about 0.0003 nats under every measured difference; 115 of the 162
   entries of the sensitivity table are below two of their standard errors;
   and a ladder that reads the table entry by entry is worse than a ladder
   that ignores it at every size down to 22% of the exact cache (the selection
   effect). With increases measured against a null read, the cost of a width
   taken from one run with all layers lowered, and its distribution over the
   layers taken from the pooled 2-bit entries alone, the ladder stays within
   the resolution of the one without sensitivities where the layers do not
   differ and lowers its loss by 15 to 42% on the test split (26 to 48% on
   held-out text) where the cache is squeezed to 25 to 16% of its exact size.
   After the rotation the layers of this model differ measurably only at
   2 bits; what differs at every width is the two paths.

4. **In-place, allocation-free conversion with charged cost.** Pages are
   rewritten where they are and their blocks shrink; a cache that is exactly at
   its budget can still be demoted. The conversion time (kernel and host part)
   is measured and is part of every reported latency.

5. **Portable native kernels and an open implementation.** The MLA-specific
   kernels in the literature require Hopper-class hardware. Ours are written in
   Triton, read 16/8/4/2-bit pages in any mixture, and are validated against a
   reference implementation bit for bit (storage) and within operand-rounding
   tolerance (attention output). The measured read cost is reported for a
   consumer GPU as well.

## 3. What is *not* claimed

* Not a new transformation and not a better quantiser for a fixed
  configuration. Fixed Hadamard rotations of the MLA cache are a baseline in
  QuantMLA, and its learned transformations improve further what a given
  number of bits preserves. They are orthogonal to deciding *when and where*
  to spend bits and could replace our fixed rotation (the nested property
  needs a shared range per group, nothing else). We reproduce QuantMLA's
  round-to-nearest and QuaRot baselines from its equations, not its learned
  transformations (code unreleased).
* Not a faster bfloat16 kernel than FlashMLA.
* Not a mechanism for returning physical memory to another tenant (see
  Elastic KV Cache); the budget is a constraint on bytes in use.
