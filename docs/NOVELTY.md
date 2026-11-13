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
| **QuantMLA** (Su et al., arXiv:2609.36760; code not released) | MLA | fixed: 4-bit or 2-bit content, 4-bit RoPE; learned offline transforms; 4 sink + 128 recent tokens exact | static | no ("without additional quantization") | no | fixed split | yes, on FlashMLA (Hopper) |
| **FlashMLA** (DeepSeek; github.com/deepseek-ai/FlashMLA) | MLA | bfloat16 (FP8 content layout for V3.2) | - | no | no | - | bfloat16 kernel, Hopper/Blackwell data-centre |
| **KIVI** (Liu et al., ICML 2024) | standard | fixed 2 or 4 bit, recent window exact | static | once, when a token leaves the window | no | - | yes (A100) |
| **KVTuner** (Li et al., ICML 2025) | standard | per-layer key/value bit pairs by offline search | static | no | yes | - | reuses KIVI's kernel |
| **MultiAlloc** (Zhou et al., arXiv:2610.18642) | standard | per-layer bits + protected tokens by offline dynamic programme | static, fixed budget | no ("no online allocation") | yes | - | not stated |
| **ARKV** (Lei & Ilager, arXiv:2603.08727) | standard | per token: bfloat16 / FP8 / evicted, re-assigned every step | fixed per-layer token budget | yes (towards FP8 and eviction) | per-layer ratio | - | no (de-quantises, standard attention) |
| **Don't Waste Bits** (Haeri Boroujeni et al., arXiv:2604.04722) | standard | per token by a learned selector, when written | none explicit | no | no | - | not stated |
| **CacheGen** (Liu et al., SIGCOMM 2024) | standard | per chunk compression level by network bandwidth | bandwidth, not memory | no | 3 layer groups | - | no (decoded to full tensors) |
| **Elastic KV Cache** (Sivashanmugam, arXiv:2608.23658) | standard | no quantisation; resizes the KV pool at run time | dynamic pool size | - | - | - | - |
| **Matryoshka Quantization** (Nair et al., arXiv:2502.06786) | *weights* | nested int8/4/2 weights, trained | static per deployment | - | mix-and-match | - | - |
| **This project** | MLA | online, per layer and per path, along a calibrated nested ladder | **changes during serving** | **yes, in place, by truncating nested codes** | yes | **separately budgeted** | yes, Triton, any CUDA GPU |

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

3. **A nested, per-layer, two-path allocation.** Static optima for different
   budgets are not reachable from one another by lowering precision only. The
   demotion ladder orders single steps by loss per byte on each item's convex
   hull; its plans are nested, coincide with the exact static optimum on convex
   curves, and treat the content latent and the RoPE key of every layer as
   separate items.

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

* Not a better quantiser. QuantMLA's learned transformations improve what a
  given number of bits preserves; they are orthogonal to deciding *when and
  where* to spend bits and could be applied underneath our codes (the nested
  property needs a shared range per group, nothing else).
* Not a faster bfloat16 kernel than FlashMLA.
* Not a mechanism for returning physical memory to another tenant (see
  Elastic KV Cache); the budget is a constraint on bytes in use.
