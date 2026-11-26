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
| Hadamard rotation, then mid-tread, one scale per token | +0.0003 | +0.0160 |
| Hadamard rotation of the normalised latent, then mid-rise, one scale per token | +0.0006 | +0.0163 |
| Hadamard rotation of the normalised latent, then affine (QuantMLA's QuaRot baseline) | +0.0007 | +0.0204 |
| Hadamard rotation, then affine round-to-nearest, 64 coordinates | +0.0002 | +0.0081 |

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
quantised tokens competing in the same softmax as they do in the cache. For
DeepSeek-V2-Lite, in the layer that mid-rise codes change most (layer 10):

| content latent stored as | bits | attention KL | attention mass on quantised tokens | change of the layer output | same, exact weights |
|---|---|---|---|---|---|
| mid-rise, one scale per token | 4 | 0.66 | +0.105 | 18 | 0.024 |
| mid-tread, one scale per token | 4 | 0.011 | +0.001 | 0.007 | 0.004 |
| Hadamard rotation, then mid-rise | 4 | 0.002 | +0.000 | 0.001 | 0.001 |
| mid-rise, one scale per token | 2 | 5.7 | +0.366 | 188 | 0.52 |
| mid-tread, one scale per token | 2 | 0.22 | -0.100 | 0.12 | 0.10 |
| Hadamard rotation, then mid-rise | 2 | 0.03 | +0.011 | 0.02 | 0.01 |

(the exact model puts 0.25 of the attention mass of this layer on the
quantised part of the context; output change: squared change of the attention
output in the residual stream relative to its squared norm). A mid-rise code
reads every coordinate that is small against the range back as plus or minus
half a step. A token whose range is set by one large coordinate thus gets a
large error in all its other coordinates, and its attention score a large
error with it. The *variance* of the score error is small - 1% of the variance
of the scores at 4 bits, the same as for the mid-tread code - but the softmax
follows the largest scores: a few tokens with large positive errors take
attention away from the others, the attention distribution diverges (KL 0.66
against 0.011) and a tenth of the mass moves onto quantised tokens. With the
attention weights of the exact model the same quantised values change the
output by 2% of its squared norm; with the disturbed weights, by 18 times its
squared norm. A mid-tread code loses the small coordinates instead of
inflating them: at 4 bits the attention hardly changes, at 2 bits it recedes
to the tokens that are still exact - the harmless direction - and the output
changes a thousand times less than with the mid-rise code. After the rotation
every coordinate fills the range and neither effect is left. (In the small model the same
comparison comes out through the value path: mid-rise and mid-tread codes
disturb the attention of its most affected layer equally, KL 0.56 and 0.43,
but mid-rise changes the output 23 times more.)

**The latent basis.** MLA touches a cached content latent only through two
matrices: scores use `W_UK c`, the output is `W_UV sum_j a_j c_j`. For any
invertible `T` the cache can hold `T c` if both matrices are multiplied by
`T^-1` once; scores and outputs are unchanged and a read costs exactly what
it cost before. The only new work is `T c` for a token that enters the cache,
one 512 x 512 product per layer. We use a randomised Hadamard rotation
(`H diag(+-1) / sqrt(d_c)`, no data needed): every new coordinate is a signed
mean of all old ones, so the coordinates become Gaussian-like with zero-mean
errors, and the mid-rise code - one more level than mid-tread, nested by
shifts - is the better of the two rules at 2 bits. Where the rotation is
applied matters: rotating the latent the attention consumes (after the gain of
its RMSNorm) loses 0.0102 nats at 2 bits, rotating the normalised latent
before the gain 0.0163, and equalising the channels before rotating 0.033.
The rotation spreads the error evenly over the coordinates of the vector it is
applied to, and it is the latent after the gain that `W_UK` and `W_UV` read.
The form before the gain is the one that fuses into the weights without any
work at run time and the one QuantMLA uses for its transformations and for its
QuaRot baseline; ours costs the product mentioned above.

**The RoPE key** is cached after the position encoding has rotated it, and the
query it meets is computed and rotated at every step. The score of the two is
unchanged if the cache holds `T_r k` and the rotated query is multiplied by
`T_r^-1` - any invertible `T_r`, at one 64 x 64 product per query and per
cached token. (A transform cannot be folded into the projection weights in
front of the position encoding unless it commutes with it, which only scalings
and rotations of whole rotation planes do; that is the family QuantMLA learns.
Its QuaRot baseline uses the rotation after the position encoding, as we do.)
Loss when every layer stores the RoPE key in the given format, content latent
at 8 bits:

| RoPE key stored as | 4 bits | 2 bits |
|---|---|---|
| mid-rise, one scale | +0.0194 | +4.65 |
| mid-tread, one scale | +0.0157 | +0.266 |
| affine round-to-nearest (QuantMLA's quantiser) | +0.0046 | +0.554 |
| planes equalised, then mid-rise | +0.0457 | +3.28 |
| mid-rise, four scales | +0.0041 | +1.28 |
| **Hadamard rotation, then mid-rise, one scale** | **+0.0021** | **+0.172** |
| Hadamard rotation, then mid-rise, four scales | +0.0013 | +0.049 |

The rotation makes the 4-bit RoPE key nearly free. Two bits remain expensive
for this path, and they would save only 16 bytes per token and layer; the
layer-wise allocation of Section 6 decides where, if anywhere, to use them.

The basis is stored with the checkpoint (`latent_basis.pt`, written by
`scripts/fit_basis.py`) and applied by `load_model`; the folded matrices are
kept in float32 because `W T^-1` is not representable in bfloat16. The model
is the same function in any basis (`tests/test_basis.py`, float64; with the
released weights in float32 the logits of the rotated model differ from the
reference implementation by 4e-6 on average, like those of the unrotated one,
`results/reference_check_*.csv`). Baseline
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

### 5.3 Kernel tuning and Roofline analysis (RTX 5060 Ti `sm_120` and H200 `sm_90`)

The raw numbers are in `results/kernel_latency_{rtx5060ti,h200}_*.csv` and
`results/traces/`. Profiling the first implementation on both GPUs revealed
three microarchitectural bottlenecks that drove the final design:

| Bottleneck observed (baseline) | Fix implemented | Measured effect |
|---|---|---|
| Element-wise per-group scale multiply dominated integer reads (`g = 64`). | Scale folding (`content_group = d_c`, one scale per token). | Cuts latency ~2x vs `g = 64`; removes 1 multiply per cached number. |
| `tl.interleave` was slower than strided streams and broke narrow latents in Triton 3.6. | Strided streams (`f, f + NS, ...`) matched against strided query slices. | Portable, exact across all widths. |
| Fusing the masked tail-page loop into the exact bfloat16 kernel caused `255 regs` and **`118` register spills** (`1.99 TB/s`, 41% HBM3e peak on H200). | Specialise full-page bfloat16 splits with `HAS_TAIL=False` (when `>= 2 * SM` full splits), process a full 64-token page per tile (`BLOCK = 64, num_warps = 4, num_stages = 2`), pass `q_c`/`q_r` directly without host `cat`/cast. | Cuts Hopper exact kernel to `183 regs / 0 spills` (`136 regs / 0 spills` on `sm_120`), fitting 2 CTAs/SM on H200 (228 KiB SMEM): H200 exact jumps **1.99 → 3.67 TB/s** end-to-end (**4.11 TB/s** kernel-only = 86% peak); RTX 5060 Ti hits **398 GB/s** (89% peak). |
| Promoting `uint8` codes to `int32` + `cvt.rn.f16.s32` emitted **1,260 `cvt`** instructions per 136 MMAs; RoPE stayed live across content tiles. | IEEE-754 binary16 magic-bias bitcast (`0x6401 \| (u << 1)` minus bias for mid-rise, `0x6400 \| u` for mid-tread), evaluate RoPE before unpacking content, `BLOCK = 64`. | Cuts PTX `cvt` **4–6x** (`1,260 → 244–415`), `0–2` spills; speeds up low-bit reads **1.5–1.6x** on RTX 5060 Ti (now **2.45–2.63x faster than exact** at 1M tokens) and **1.44–1.99x** on H200. |
| `_merge_kernel` used `grid = (B,)` (leaving 94% of H200 SMs idle at `B = 8`) with 64 FP32 divisions; fixed `split_pages = 8` starved SMs at small shapes and bloated merge traffic at large shapes. | 2-D merge grid `(B, d_c / 64)` with single reciprocal `1 / total` and `count == 1` fast path; SM-aware `split_pages = 0`. | Cuts small-batch latency up to **1.4–1.6x** and large-batch partial traffic by 2x. |
| In-place conversion was 76–95% host-bound (Python `shrink` loop + 5 H2D transfers) and used a 1-warp strided 2-pass encode kernel. | `BuddyAllocator.shrink_many`, merged H2D transfers, single-pass coalesced `T_BLK` loads with register `tl.split` + `tl.debug_barrier()` and `tl.div_rn` (bit-identical to host codec). | Cuts total conversion cost **1.4–2.6x** on both GPUs (RoPE kernels **1.5–2.4x** faster). |
| Unfused `RMSNorm` (~656 launches/step) and `apply_rope` (~432 launches/step) caused 2,347 launches/step on H200. | Fused Triton `fused_rms_norm` (preserving cast-before-gain) and `fused_apply_rope` (`mlakv/kernels/ops.py`), pre-transposed basis matrices with direct `bmm`. | Cuts H200 launches **2,347 → 1,529/step** (-35%), lowering DeepSeek-V2-Lite step time from 26–28 ms to 23–25 ms. |

**Why low-bit reads win 2.6x on RTX 5060 Ti yet stay slower than exact on H200.**
MLA decode (`H = 16, d_c = 512, d_r = 64`) performs ~34.8K FLOPs per token, so its
arithmetic intensity is 30.2 FLOPs/byte (BF16), 60.0 (8/8) and 107.5 (4/8) —
all strictly below the H200 Tensor Core ridge point of 206 FLOPs/byte
(989 TFLOP/s / 4.8 TB/s). Exact BF16 is indeed HBM-bound and reaches 77–86% of
H200 HBM3e bandwidth once spills are removed. However, integer pages must unpack
every element through the CUDA-core (SIMT) pipeline before Tensor Core `mma`.
H200 delivers 10.7x the memory bandwidth of RTX 5060 Ti (4.8 vs 0.448 TB/s) but
only ~2.8x the SIMT ALU rate (~67 vs ~24 TFLOP/s FP32) — a **3.8x lower
SIMT-to-bandwidth ratio** (14.0 vs 53.6 OPs/byte). On H200, reducing traffic
3.5x from 8/8 (`1.94 ms`) to 2/4 (`1.72 ms`) at 4M tokens lowers latency by
only 11%, proving that in-register Triton unpacking saturates the SIMT issue
ceiling before HBM3e; on RTX 5060 Ti, ample SIMT headroom turns the same byte
reduction into a 2.6x wall-clock speedup.

## 6. Deciding the precision (`mlakv/calib`, `mlakv/policy`)

### 6.1 Calibration

For every item (layer, path) and every reduced bit width, the loss increase on
calibration text when *only that item* is degraded is measured directly
(`measure_sensitivity`). Differences are paired per token; a degraded forward
restarts at the affected layer, which halves the cost. Three things make the
table usable; each was added after a measurement showed that it was needed.

**Null reads.** A degraded run is not compared with the plain exact run but
with a run that takes the read path of a quantised cache with unchanged values
(`quant/readspec.SAME`). The model computes in bfloat16: a read that changes no
value but forms the attention sums in another order flips rounding decisions,
and they propagate. With DeepSeek-V2-Lite the loss of 98% of the test tokens
changes, by 0.03 nats on average and by up to 1.1 nats, although nothing was
quantised; the mean over 187,000 tokens moves by -0.0003 +- 0.0001 nats (the
`null-read` row of the static table, columns `changed`, `abs_dnll`,
`max_abs_dnll`). Every comparison with the plain run therefore contains the
plain run's own realisation of that noise: all nearly lossless configurations
of the static table come out "better than exact" (by 0.0001 to 0.0003 nats),
and all entries of a sensitivity table measured against the plain run share
one offset.
Against the null read of the same layer, an entry and its reference are the
same computation on different values, and each layer has a reference of its
own. The `null-read` row also states the resolution of the static table:
differences of about 0.0003 nats and below are not resolved.

**Levels.** For every path and width the table also holds the loss increase of
lowering *all* layers at once, against the null read of all layers. One such
run carries the numerical noise once; the sum of `L` single-item entries
carries it `L` times, and all entries of a layer share the noise of that
layer's null run. For DeepSeek-V2-Lite (64 calibration windows) an entry has
a standard error of 0.00012 to 0.00027 nats, the sum of a group's 27 entries
therefore about 0.0007, and a level 0.00015 to 0.0005 (0.0015 for the RoPE key
at 2 bits). The levels are -0.0003 / +0.0001 / +0.0075 nats for the content
latent at 8 / 4 / 2 bits and 0.0000 / +0.0010 / +0.103 for the RoPE key. The
sums of the entries agree with them within these errors except for the RoPE
key at 2 bits, where lowering all layers together costs 1.4 times the sum of
the single layers (0.103 against 0.076).

**Estimates: how much from the levels, where from one pooled profile**
(`allocation_table`, estimator `profile`). Most entries are smaller than their
own standard error. An allocator that reads such a table entry by entry
prefers, of all layers, those whose errors happened to be negative: the
smallest of `L` noisy numbers is too small on average (the winner's curse).
For DeepSeek-V2-Lite 115 of the 162 entries are smaller than two of their
standard errors (113 of the 135 that are not 2-bit RoPE entries), and a ladder
built entry by entry, with two standard errors added to each (`nopool-ladder`
rows of the static table), is worse than the ladder that ignores the table at
every cache size down to 22% of the exact cache, by up to 0.0020 nats: more
than the whole cost of storing everything at 4 bits (0.0017). The estimates the
allocators use are formed differently:

1. *How much a width costs* is the level: one run, one error.
2. *Where it costs* is taken from the entries of the lowest width, 2 bits, the
   only width at which entries are large enough to be measured. A
   random-effects model `x_l = mu + u_l + e_l` is fitted to the entries `x_l`
   of a path with their standard errors `s_l` (`Var e_l = s_l^2`). The
   between-layer variance `tau^2 = Var u_l` is the moment estimate of
   DerSimonian and Laird, taken as zero unless the layers differ significantly
   (Cochran's test at the 1% level; the moment estimate alone is positive in
   almost half of all groups of identical layers, and what it lets through is
   noise again). Every entry is shrunk towards the mean,
   `mu + tau^2 / (tau^2 + s_l^2) (x_l - mu)`.
3. An entry more than three standard deviations `sqrt(s_l^2 + tau^2)` above
   the mean is set apart, kept as measured, and the model is fitted again
   without it. (One layer of the small model carries 86% of the 2-bit loss of
   its path. The normal model has no place for it and would pull it into the
   group.)
4. The group is moved so that its mean is the 2-bit level divided by `L`.
5. These 2-bit estimates give every layer its share of the loss of its path;
   the 4-bit and 8-bit levels are distributed over the layers in the same
   shares. The reasoning: while the quantisation error is small, the loss a
   layer adds is its curvature times the error variance, so two widths differ
   by a factor that is common to all layers.
6. The estimates are made non-negative and non-decreasing as bits are removed.

Only the levels (six runs and a null read) and the 2-bit entries (`2 L` runs
and `L` null reads) enter; the 4- and 8-bit entries are measured for the
comparisons below and are not needed by the method.
`results/estimates_<model>_g<G>.csv` lists every entry next to its estimate.

The additive model "loss of a plan = sum of its items" is checked on mixed
plans and on held-out windows (`check_additivity`), with the sum of the
estimates and, for comparison, the sum of the raw entries. For
DeepSeek-V2-Lite and the ten plans the allocators chose at compression ratios
from 1.3 to 7.0, the `profile` estimates miss the loss measured on held-out
windows by 0.0003 nats on average and by 0.0005 at most (the sum of the raw
entries by 0.0004 and 0.0008, with a negative prediction for two plans). At the
end of the ladder, with both paths at 2 bits in all layers, the loss is 0.138
where the estimates add up to 0.111 and the raw entries to 0.083: there the two
paths interact, and the additive model is too optimistic. For 24 random plans,
in which a quarter of the layers store 2-bit RoPE keys, the estimates predict a
fifth too much (median measured / predicted 0.80: they are fixed to the level,
i.e. to all layers at once), the raw sums an eighth too little (1.14).

How the table is read was decided on the same held-out windows, not on the
test split (`experiments/estimator_check.py`, `results/estimator_check_*.csv`):
the ladders of five readings are cut at twelve budgets and the plans are
measured. For DeepSeek-V2-Lite, in nats per token (standard errors 0.00015 to
0.0005):

| Cache size | levels and profile | every width pooled | ... without Cochran's test | entry by entry | table ignored |
|---|---|---|---|---|---|
| 50% (8 / 8 bits) | 0.0000 | 0.0000 | +0.0004 | +0.0010 | 0.0000 |
| 40% | +0.0001 | +0.0001 | +0.0003 | +0.0014 | +0.0001 |
| 28% (4 / 8) | +0.0004 | +0.0004 | +0.0008 | +0.0016 | +0.0004 |
| 25% (4 / 4) | +0.0012 | +0.0010 | +0.0014 | +0.0024 | +0.0016 |
| 22% | +0.0020 | +0.0022 | +0.0020 | +0.0031 | +0.0031 |
| 19% | +0.0028 | +0.0028 | +0.0031 | +0.0039 | +0.0054 |
| 17% (2 / 8) | +0.0041 | +0.0041 | +0.0036 | +0.0054 | +0.0066 |
| 16% | +0.0057 | +0.0057 | +0.0052 | +0.0066 | +0.0079 |
| 14% (2 / 4) | +0.0085 | +0.0085 | +0.0085 | +0.0088 | +0.0085 |

| Best reading, or within one standard error of it | levels and profile | every width pooled | ... without the test | entry by entry | table ignored |
|---|---|---|---|---|---|
| DeepSeek-V2-Lite (12 budgets) | 10 | 10 | 7 | 2 | 7 |
| small model (12 budgets) | 11 | 7 | 7 | 9 | 5 |

Reading the table entry by entry is worse than ignoring it at 7 of 11 budgets
on DeepSeek-V2-Lite. Pooling every width on its own (the second column, which
needs the entries of all three widths) is as good as the profile on this
model, where the layers do not differ at 4 and 8 bits anyway, and worse on the
small model: it cannot see that the layer that is costly at 2 bits is also the
costly one at 4 bits, and on the test split it loses 0.0014 nats at the size
of the 4 / 4 plan where the profile loses 0.0006 (`static_quality_*_perwidth.csv`).
Without Cochran's test the estimates are slightly better at three tight budgets
(by about one standard error) and worse at the six wide ones (by about two).
The profile was adopted: it is at least as good on both models and needs a
third of the measurements. Between 25% and 16% of the exact cache it lowers
the loss of the ladder that ignores the table by 26 to 48% on held-out text
(15 to 42% on the test split).

The statistics are standard; the references are: R. DerSimonian and N. Laird,
"Meta-analysis in clinical trials", Controlled Clinical Trials 7(3):177-188,
1986, doi:10.1016/0197-2456(86)90046-2 (random-effects model and the moment
estimate of the between-item variance); W. G. Cochran, "The combination of
estimates from different experiments", Biometrics 10(1):101-129, 1954,
doi:10.2307/3001666 (the test for differences between the items); E. B. Wilson
and M. M. Hilferty, "The distribution of chi-square", Proceedings of the
National Academy of Sciences 17(12):684-688, 1931, doi:10.1073/pnas.17.12.684
(the quantile approximation used for that test); J. E. Smith and R. L.
Winkler, "The optimizer's curse: skepticism and postdecision surprise in
decision analysis", Management Science 52(3):311-322, 2006,
doi:10.1287/mnsc.1050.0451 (why choosing by noisy estimates disappoints).

### 6.2 Static allocation (baseline)

`optimal_static_plan` solves the multiple-choice knapsack exactly by dynamic
programming: the best plan for a fixed bytes-per-token budget under the
additive model. This is the strongest form of "static sensitivity allocation".

Both allocators (this one and the ladder below) read the estimates of 6.1.
`estimator="pooled"` pools every width on its own; `estimator="ucb"` is the
earliest rule, every entry on its own with two standard errors added
(`SensitivityTable.conservative`), with which the `nopool-ladder@...` rows of
the static table are built.

### 6.3 The demotion ladder (ours)

An online controller cannot use the static optima of different budgets: going
from one to the next may require *raising* the precision of some item, which is
impossible for tokens that are already stored. `demotion_ladder` therefore
orders all single demotion steps by loss increase per byte saved (on the lower
convex hull of every item's size/loss curve). The plans along the ladder are
nested by construction, and on convex curves they coincide with the static
optima (tested). The two paths enter as separate items, which is how the RoPE
key gets its own budget. Steps of equal cost per byte keep the order of the
layers, so a group that the estimator has made flat is lowered from the first
layer to the last, exactly as the ladder without sensitivities does it.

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
fixed fraction of the resulting capacity and the budget trace changes every
few service times. The default offered load is 0.6: under the dips trace
(budget at 35% for 40% of the time) the exact cache then has capacity to spare
on average (0.74) and is overloaded only during the dips. At 0.8, the value of
the first runs, its queue grew for the whole run and the latency percentiles
measured the length of the run. The same script therefore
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
