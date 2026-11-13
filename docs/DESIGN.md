# Design

This document explains what the system does and why it is built this way. It is
written to be read next to the code; every section names the module it
describes.

## 1. Problem

A decoder-only transformer keeps, for every token it has seen, the keys and
values of every layer (the KV cache). Multi-head Latent Attention (MLA,
DeepSeek-V2) shrinks that cache: per token and layer it stores one *content
latent* `c` (`d_c` numbers) from which the keys and values of all heads are
derived, plus one *RoPE key* `k^R` (`d_r` numbers) that carries the position.
For DeepSeek-V2-Lite that is 512 + 64 = 576 numbers, 1,152 bytes in bfloat16,
31,104 bytes per token over its 27 layers. A sequence of 32,000 tokens still
occupies about 1 GB, and a server holds many sequences.

Existing work stores this cache at one fixed, lower precision (SnapMLA: FP8
content; QuantMLA: 4-bit or 2-bit content, 4-bit RoPE keys). The question of
this project is different: **the memory a server can give to the cache changes
over time. Can the cache follow that budget by changing the precision of what
it already holds, and does that give a better latency at the same quality than
a fixed precision or than the standard remedy of pre-empting requests?**

Hypotheses tested by the experiments:

* **H1 (two paths).** At equal bytes, the RoPE key needs more bits than the
  content latent; budgeting the two paths separately beats giving both the same
  precision.
* **H2 (layers).** Layers differ strongly in how much they suffer from
  quantisation; an allocation calibrated per layer beats a uniform one at equal
  bytes.
* **H3 (online control).** Under a fluctuating budget, lowering precision on
  demand yields a lower tail latency than an exact cache that must queue or
  pre-empt, at a quality loss smaller than that of a cache that is always
  stored at the precision the worst moment requires - also after the cost of
  converting pages is charged.
* **H4 (read cost).** Reading a low-precision page is faster than reading an
  exact page once the context is long enough for memory traffic to dominate;
  below that length the extra unpacking makes it slower.

Each of them can fail; the report states the outcome either way.

## 2. The model with a true latent cache (`mlakv/model`)

The public reference implementation of DeepSeek-V2 decompresses `c` into
per-head keys and values and caches those (5,120 numbers per token and layer).
We re-implemented the model so that attention reads only `(c, k^R)`:

```
score_h(t, j) = (W_UK,h^T q^C_h(t)) . c_j  +  q^R_h(t) . k^R_j        (absorbed query)
out_h(t)      = W_UV,h ( sum_j a_h(t, j) c_j )                         (absorbed output)
```

`MLAAttention.project` returns the absorbed queries and the two cache entries,
a cache backend returns `sum_j a c_j`, `MLAAttention.output` applies `W_UV`
and the output projection. Everything downstream depends only on this
interface. Equivalence with the reference is tested
(`tests/test_model_equivalence.py`, details in `docs/THIRD_PARTY.md`).

## 3. Storage formats (`mlakv/quant/codecs.py`, `mlakv/model/basis.py`)

### 3.1 Nested codes

A page is stored either exactly (bfloat16) or as integer codes of 8, 4 or 2
bits with one float16 scale `s = max |x|` per token and group of coordinates.
Two rounding rules are implemented:

```
mid-rise    u  = clamp(floor((x / s + 1) * 2^(b-1)), 0, 2^b - 1)        256 / 16 / 4 levels, none at zero
            x^ = (2u + 1 - 2^b) * s / 2^b
mid-tread   u8 = clamp(round(127 x / s), -127, 127) + 127                255 / 15 / 3 levels around zero
            u4 = u8 // 17,   u2 = u4 // 5
            x^ = (u_b - M_b) * w_b * s / 127       M = 127, 7, 1    w = 1, 17, 85
```

Both have the property the system is built on: **the codes are nested**. A
coarser code is a function of the finer one - a bit shift for mid-rise, an
integer division for mid-tread (255 = 17 * 15 and 15 = 5 * 3, so every cell of
the coarser quantiser is the union of an odd number of finer cells around the
same level). Consequences:

1. Lowering the precision of a stored page needs neither the original values
   nor a new scale.
2. The result is *bit-identical* to quantising the original values directly at
   the lower precision. A token's stored value therefore depends only on its
   current bit width, never on the sequence of budget changes it went through
   (tested: `test_truncating_codes_equals_direct_quantisation`,
   `test_stepwise_demotion_is_bit_identical_to_direct`).
3. Simulation is exact: "exact value + current bit width" fully describes the
   cache, which is what makes the fast evaluation path of Section 7 valid.

The price is that all bit widths share the range `s`.

### 3.2 The basis in which the latent is quantised

The first measurements on DeepSeek-V2-Lite showed that the format matters more
than anything else in the system (`experiments/codec_study.py`,
`results/codec_study_deepseek-v2-lite.csv`; loss increase in nats over the
exact cache when every layer stores its content latent in the given format,
RoPE key at 8 bits, WikiText-103 test):

| content latent stored as | 4 bits | 2 bits |
|---|---|---|
| mid-rise, one scale per token | +0.340 | +8.34 |
| mid-rise, one scale per 64 coordinates | +0.0056 | +0.513 |
| mid-tread, one scale per token | +0.0023 | +0.171 |
| mid-tread, one scale per 64 coordinates | +0.0009 | +0.057 |
| affine round-to-nearest, 64 coordinates (QuantMLA's quantiser) | +0.0006 | +0.0148 |
| channels equalised, then mid-rise, one scale per token | +0.117 | +0.962 |
| **Hadamard rotation, then mid-rise, one scale per token** | **+0.0007** | **+0.0102** |
| Hadamard rotation, then mid-rise, one scale per 64 coordinates | +0.0000 | +0.0057 |
| Hadamard rotation, then mid-tread, one scale per token | +0.0003 | +0.0159 |

What the latents look like explains the first row: a few channels are
consistently much larger than the rest (the largest coordinate of a token is 5
to 13 times its root-mean-square value, against 3.2 for a Gaussian vector of
this width; eight of the 512 channels hold 20-60% of the energy). The range
follows the largest coordinate, the other coordinates fall into the two
innermost cells of a mid-rise code and are read back as plus or minus half a
step.

The sixth row shows that the size of the error is not what is wrong with
that. Dividing every channel by its root-mean-square value makes the
coordinates of a token alike and lowers the mean squared error fivefold - as
much as the rotation does - but the loss stays at 0.12, while the mid-tread
code of the third row has the mean squared error of the first row and loses
0.002. Nor is it a constant offset (`mean_relative_bias` in the study): at 4
bits the mean of the error over tokens is below 0.03% of the energy of the
latents for every candidate, the failing ones included, and at 2 bits it is
the same for mid-rise and mid-tread codes with one scale per token (1.9% and
1.7%), whose losses differ fifty-fold.

`experiments/attention_shift.py` looks at one layer at a time, with exact and
quantised tokens competing in the same softmax as they do in the cache. In the
most affected layer of the small model, at 2 bits:

| content latent stored as | attention KL | attention mass on quantised tokens | change of the layer output | same, exact weights |
|---|---|---|---|---|
| mid-rise, one scale per token | 0.56 | +0.10 | 4.60 | 1.68 |
| mid-tread, one scale per token | 0.43 | -0.11 | 0.20 | 0.26 |
| Hadamard rotation, then mid-rise | 0.09 | -0.00 | 0.13 | 0.11 |

(output change: squared change of the attention output in the residual stream
relative to its squared norm). The two codes without rotation disturb the
attention distribution about equally; what separates them is the value path.
A mid-rise code reads every coordinate that is small against the range back
as plus or minus half a step - an error much larger than the coordinate, and
as deterministic as the coordinate itself, so it does not average out over the
tokens a head attends to. The layer output changes by more than its own norm
even with the exact attention weights (1.68), and the noisy scores draw
additional attention to the quantised tokens (+0.10), which makes it worse
(4.60). A mid-tread code loses the small coordinates instead: the output
changes six times less and attention recedes to the tokens that are still
exact, which is the harmless direction. After the rotation every coordinate
fills the range, the error is small against the coordinate, and both effects
are gone.

**The latent basis.** MLA touches a cached content latent only through two
matrices: scores use `W_UK c`, the output is `W_UV sum_j a_j c_j`. For any
invertible `T` the cache can hold `T c` if both matrices are multiplied by
`T^-1` once; scores and outputs are unchanged and a read costs exactly what
it cost before. The only new work is `T c` for a token that enters the cache,
one 512 x 512 product per layer. We use a randomised Hadamard rotation
(`H diag(+-1) / sqrt(d_c)`, no data needed): every new coordinate is a signed
mean of all old ones, so the coordinates become Gaussian-like with zero-mean
errors, and the mid-rise code - one more level than mid-tread, nested by
shifts - is the better of the two rules (last rows). Equalising before
rotating is worse than rotating alone (+0.0014 / +0.033): the rotation alone
spreads the error evenly in absolute terms, equalisation makes it proportional
to the size of a channel.

The RoPE key has less freedom: the stored key must remain a key that the
position encoding has rotated plane by plane, and only a scaling of whole
planes commutes with that. Scaling the planes to equal size does not help
(4 bits: +0.046 against +0.019 without). The RoPE key therefore stays in the
reference basis; its 4-bit code costs +0.019 when used in every layer, which
the layer-wise allocation of Section 6 avoids where it is expensive.

The basis is stored with the checkpoint (`latent_basis.pt`, written by
`scripts/fit_basis.py`) and applied by `load_model`; the folded matrices are
kept in float32 because `W T^-1` is not representable in bfloat16. The model
is the same function in any basis (`tests/test_basis.py`, float64). Baseline
codecs are defined on the latents of the reference model and are applied
there (`InBasis`), so a baseline row means the same with and without a basis.

### 3.3 Scale granularity: accuracy versus read speed

`content_group = 64` stores eight scales per token for the content latent,
`content_group = d_c` one. One scale per token allows *scale folding* in the
read kernel (Section 5.2) and costs 14 bytes less per token and layer. In the
rotated basis the finer scales buy little (table above), so one scale per
token is the main configuration and eight scales the ablation. The RoPE key
is 64 wide and always has one scale.

### 3.4 Baseline formats

`FP8E4M3` (per-token scaled 8-bit float; the cache format of SnapMLA) and
`AffineInt` (per-token asymmetric affine round-to-nearest with groups of 64;
the quantiser of QuantMLA) exist for comparison. They are not nested and are
only available in the simulated/reference path.

## 4. The cache (`mlakv/cache`)

### 4.1 Reference backend: the specification

`ReferenceCache` keeps the exact entries and a codec tag per page and serves
`codec.qdq(exact)`. It is slow and simple and defines what a read must return.

### 4.2 Arena backend: the real thing

`ArenaCache` holds one byte arena on the GPU.

* **Pages** of 64 tokens per sequence, layer and path. Page sizes for
  DeepSeek-V2-Lite: content 64 / 32 / 16 / 8 KiB at 16 / 8 / 4 / 2 bits, RoPE
  8 / 4 / 2 / 1 KiB, scale pages 1 KiB (8 scales) or 128 B (1 scale).
* **Buddy allocator** (`allocator.py`). All sizes are powers of two, so blocks
  split and merge without internal fragmentation. The allocator counts the
  bytes of live blocks; that count is what the *budget* constrains.
* **In-place demotion.** A demotion overwrites the beginning of the page's own
  block with the smaller representation and then shrinks the block, returning
  its tail. No page-table entry changes and - important under pressure - a
  demotion needs no free memory. The conversion kernels are safe to run in
  place because one warp walks a page token by token and a token's destination
  never reaches the next token's source (`kernels/convert.py`).
* **Compaction.** The tail a demotion returns is a smaller block whose buddy is
  still in use, so it cannot merge into a block large enough for a new
  bfloat16 page. The first full-size run made this visible: with every page
  demoted to 8 bits, half of the arena was free and no page could be
  allocated. When the free blocks cannot supply the pages of a step, the cache
  therefore compacts the arena (`ArenaCache.compact`): for every block size the
  half-free parent blocks are paired and the used half of one is copied into
  the free half of the other, which fills one parent and frees the other
  entirely. After a pass at most one free block of each size below the largest
  remains (less than one largest block is lost). Only page-table entries
  change; work lists hold page numbers and stay valid. Compaction is lazy - it
  runs when an allocation would fail, typically during the prefill of a new
  request, which allocates dozens of pages at once - and its cost is recorded
  (`compactions`, `compaction_gib_moved`, `compaction_s` in the serving
  results).
* **Arena size.** The arena is sized for the highest budget plus 5% (scale
  pages are allocated just before their page shrinks; fragmentation that
  compaction cannot remove is below one block).
* **Invariants.** The last allocated page of a sequence (the tail page, which
  receives new tokens) is always exact; precision only goes down.

Storage is tested to be bit-identical to the reference backend for every
precision pair and every demotion path (`tests/test_arena_cache.py`).

## 5. Read kernels (`mlakv/kernels/decode.py`)

A decode step needs, per sequence, `S = Qc C^T + Qr R^T` (`[H, N]`) and
`O = softmax(S) C` (`[H, d_c]`). The `H` heads share the cached tokens, so the
work is two matrix products with `H = 16` rows and a very wide inner dimension.

### 5.1 Structure

* One specialised kernel per precision pair `(C_BITS, R_BITS)`; bit widths are
  compile-time constants.
* The host cuts every sequence into runs of equal precision pair and the runs
  into splits of a few pages; each split is one GPU program. A work list per
  layer is rebuilt only when a page changes precision, a page is added, or the
  batch changes.
* Each program runs an online softmax over its tokens and emits an unnormalised
  partial output with its running maximum and sum; a merge kernel combines the
  splits of a sequence exactly.
* Full pages are read without masks; the tail page is handled by the exact
  variant with masks.

### 5.2 De-quantisation in registers

Codes are loaded as bytes and never written back de-quantised.

* **Streams.** A byte holds `8 / b` codes of neighbouring coordinates. Field
  `f` of all bytes forms a stream that covers coordinates `f, f + NS, ...`. A
  dot product is a sum over coordinates, so it is taken stream by stream
  against the matching strided slice of the query, and every stream accumulates
  its own slice of the output. Extracting a stream is a shift and a mask; no
  re-ordering is needed.
* **Scale folding.** With one scale per token and path, the kernel multiplies
  the `[H, tokens]` score tile and the softmax weights by the scale instead of
  the `[tokens, d]` code tile: one multiply per cached number is saved.

### 5.3 Kernel tuning (measured on an RTX 5060 Ti, sm_120)

These observations fixed the defaults; the raw numbers are in
`results/kernel_latency_rtx5060ti_*.csv`. The exploration was done with Triton
3.9; the final kernels were validated again and re-measured with the pinned
Triton 3.6 (same conclusions, latencies within 4 %).

| Observation | Consequence |
|---|---|
| The element-wise scale multiply was the dominant cost of the integer path (8-bit content, 262k tokens: 0.75 ms with, 0.43 ms without; bfloat16: 0.68 ms). | Scale folding; `content_group = d_c` as the fast configuration. |
| Re-ordering sub-byte fields with `tl.interleave` made 4-bit and 2-bit reads slower than 8-bit reads, and under Triton 3.6 it returned wrong values for narrow latents. | Streams; no kernel uses `tl.interleave`. A stream narrower than 16 coordinates (only in the miniature test models) is multiplied by a broadcast product, since `tl.dot` needs an inner dimension of at least 16. |
| Tiles of 64 tokens exceed the shared memory Triton needs; 32 tokens with 4 warps was fastest for every precision. | `BLOCK = 32`, `num_warps = 4`. |
| The 1-D load of the per-token scale is about 25 % faster in its masked form than unmasked or as a 2-D load (identical values). | The (always true) mask is kept on that load, with a comment. |
| `x / s` compiles to a fast division that is not correctly rounded; codes differed from the host codec in 3 of 6,400 elements. | `tl.div_rn` in the encode kernel; codes are bit-identical since. |

## 6. Deciding the precision (`mlakv/calib`, `mlakv/policy`)

### 6.1 Calibration

For every item (layer, path) and every reduced bit width, the loss increase on
calibration text when *only that item* is degraded is measured directly
(`measure_sensitivity`). Differences are paired per token, which makes small
effects measurable; a degraded forward restarts at the affected layer, which
halves the cost. The additive model "loss of a plan = sum of its items" is
checked on mixed plans and on held-out windows (`check_additivity`).

### 6.2 Static allocation (baseline)

`optimal_static_plan` solves the multiple-choice knapsack exactly by dynamic
programming: the best plan for a fixed bytes-per-token budget under the
additive model. This is the strongest form of "static sensitivity allocation".

Both allocators (this one and the ladder below) read the *conservative* table
`max(delta, 0) + z * stderr` with `z = 2`, made monotone in the bit width
(`SensitivityTable.conservative`). Many measured increases are smaller than
their standard error; taken at face value, a noisy negative value would make
an allocator believe that lowering a layer improves the model. With the upper
confidence bound an item is only demoted early if the measurement shows that it
is cheap.

### 6.3 The demotion ladder (ours)

An online controller cannot use the static optima of different budgets: going
from one to the next may require *raising* the precision of some item, which is
impossible for tokens that are already stored. `demotion_ladder` therefore
orders all single demotion steps by loss increase per byte saved (on the lower
convex hull of every item's size/loss curve). The plans along the ladder are
nested by construction, and on convex curves they coincide with the static
optima (tested). The two paths enter as separate items, which is how the RoPE
key gets its own budget.

### 6.4 The controller

`PrecisionController` has one state variable, the *level* (number of ladder
rungs in force).

* **Protected window.** The tail page, the `recent_pages` pages before it and
  the first `sink_pages` pages of a sequence are never touched. The
  experiments use two recent pages and one sink page (64 tokens): the first
  tokens of a sequence receive attention from every later position, and
  QuantMLA protects them as well, so the comparison is like for like. The
  ablations `-nowindow` and `-nosink` remove the two protections.
* **Ageing.** Before a token is written, pages that left the window are stored
  with the plan of the current level. A page ages in all layers at the same
  moment, so the controller hands the cache all layers that share a target
  precision in one call (`ArenaCache.demote_layers`: one kernel launch and one
  bookkeeping pass). For DeepSeek-V2-Lite this replaced 54 conversion calls per
  aged page by at most six and lowered the cost of an ageing event from 7.2 ms
  to 0.5 ms on the development machine; a decode step of eight sequences
  triggers one such event every eight steps on average.
* **Pressure.** If an allocation does not fit under the high-water mark, rungs
  are applied - each lowers one item for all eligible pages of all sequences -
  until usage is under the low-water mark or the floor (the deepest level the
  operator allows) is reached. The gap between the marks batches conversions.
* **Relaxing.** Stored pages cannot get their bits back, but new pages can be
  written better again. After usage has stayed below a threshold for a number
  of consecutive steps (hysteresis) the level returns to zero, i.e. new pages
  are stored exactly again; pressure that comes back later re-applies rungs as
  needed. (`relax_step` selects a rung-by-rung return instead.)
* A controller with `adaptive=False` keeps its level; with the appropriate
  ladder it implements every static baseline, so all policies share one code
  path.

## 7. Two evaluation routes that agree

* **Teacher-forced simulation** (`quant/readspec.py`, `MLATransformer.forward`).
  One forward pass over a text window in which every query reads, for every
  earlier token, the version that token would have had at that step. Used for
  calibration and perplexity sweeps.
* **Execution** (`serve/engine.py` on either cache backend). Real prefill and
  decode steps with real conversions.

`test_engine_matches_simulated_forward_under_a_static_plan` shows that the
per-token losses of the two routes are equal (1e-9 in float64), and
`tests/test_arena_cache.py` that the GPU cache returns what the reference
defines. A number obtained by simulation is therefore a statement about the
executed system.

## 8. The serving engine (`mlakv/serve`)

A minimal continuous-batching loop: FIFO admission, chunked prefill, one
batched decode step per iteration, pre-emption of the most recently admitted
request when memory runs out (the policy of vLLM), teacher forcing so that
every generated token has a latency and a loss. Arrivals and budget changes
live on a virtual clock that advances by the measured duration of each action,
so the load is open-loop. Conversion time is part of the clock and thus of
every latency that is reported.

The time scale of a workload is tied to the machine it runs on. Before the
runs, the experiment measures the *service time* of one full batch of
simultaneous requests on the exact cache without memory pressure (after
compiling all kernels and one discarded warm-up run). The arrival rate is a
fixed fraction of the resulting capacity (offered load 0.8 by default) and the
budget trace changes every few service times. The same script therefore
produces a comparable experiment on a 16 GB card with the small model and on an
H200 with DeepSeek-V2-Lite, and every policy of a seed sees the same arrivals
and the same budget trace.

Known simplifications, stated here so that results are read correctly:

* The engine is PyTorch plus Triton without CUDA graphs; a decode step carries
  several milliseconds of launch overhead that a production engine would not
  have. All policies pay it equally.
* The byte budget is enforced on bytes in use. Returning physical memory to
  another tenant needs a mechanism such as the elastic KV pool of
  Sivashanmugam (arXiv:2608.23658) or kvcached; this project provides the
  *policy* for what to give up, not that mechanism.
* Workloads are generated from public text; no production trace is used.
