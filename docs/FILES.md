# File map

What every file is for. `src/mlakv/` is the package; everything in it was
written for this project. Files copied from elsewhere are only in
`third_party/` (see `docs/THIRD_PARTY.md`).

## Top level

| Path | Purpose |
|---|---|
| `README.md` | Overview, installation, how to run tests and experiments, results. |
| `pyproject.toml`, `uv.lock` | Package definition and the exact, locked dependency versions. |
| `Makefile` | Short commands: `make test`, `make figures`, experiment targets. |
| `LICENSE` | MIT licence of our code. |
| `docs/` | `DESIGN.md` (why it is built this way), `THIRD_PARTY.md` (external sources and what was changed), `NOVELTY.md` (comparison with the closest work), `REPRODUCE.md` (commands and hardware), `FILES.md` (this file), `zh/` (Chinese project notes). |
| `results/` | Raw CSV files of every experiment, each with an `_env.json` describing hardware, library versions and the git commit. |
| `figures/` | Figures generated from `results/` by `experiments/make_figures.py`. |
| `paper/` | LaTeX source of the report in the course template (`main.tex`, `refs.bib`, `IEEEtran.cls`); `tables/` is written by `experiments/make_tables.py`. |
| `models/`, `data/` | Created by `scripts/download.py`, `scripts/prepare_data.py` and `scripts/train_small.py`; not part of the repository. |

## `src/mlakv/` - the package

### Model (`model/`): DeepSeek-V2 architecture with a true latent cache

| File | Purpose |
|---|---|
| `config.py` | `MLAConfig` (field names of the Hugging Face config) and presets: DeepSeek-V2-Lite, a tiny test model, the small trainable model. |
| `model/rope.py` | Rotary position tables with the YaRN schedule; `apply_rope`. |
| `model/layers.py` | `RMSNorm`, `MLP`, `MoE` (router, stacked experts, grouped and dense execution). |
| `model/mla.py` | `MLAAttention`: projections, absorbed queries, output map, the decompressed oracle path; `latent_attention`, the PyTorch definition of a latent-cache read. |
| `model/transformer.py` | `MLATransformer`: teacher-forced forward (exact or with per-layer read specifications), incremental `step` against a cache backend; the `LatentCacheBackend` interface. |
| `model/basis.py` | Change of basis of the cache entries, folded into the model: randomised Hadamard rotation or channel equalisation of the content latent (`T c` cached, `T^-1` folded into `W_UK` and `W_UV`), plane-wise scaling of the RoPE key; fitting, file format. |
| `model/loader.py` | Loads released checkpoints (reference parameter names) into our modules; saves checkpoints. `map_reference_name` is the single place where reference names are translated. |
| `model/train.py` | Training forward with gradients, used for the small model; loss and backward pass with a chunked output layer (the vocabulary has 100,000 entries). |

### Storage formats (`quant/`)

| File | Purpose |
|---|---|
| `quant/codecs.py` | `NestedInt` (ours: nested mid-rise 8/4/2-bit codes), `Exact`, `FP8E4M3` (SnapMLA's format), `AffineInt` (QuantMLA's quantiser); byte accounting; byte packing shared with the kernels. |
| `quant/candidates.py` | The storage-format candidates of the design study by name (rounding rule, group size, basis); used by `codec_study.py` and `attention_shift.py`. |
| `quant/readspec.py` | Read specifications for the simulated forward: which stored version of a token a query reads (page-window and token-window protection). |

### Cache (`cache/`)

| File | Purpose |
|---|---|
| `cache/reference.py` | `ReferenceCache`: dense, slow, exact definition of cache semantics; oracle for the GPU cache and backend of the quality-only experiments. |
| `cache/allocator.py` | `BuddyAllocator`: power-of-two blocks, byte accounting, budget, in-place `shrink` / bulk `shrink_many`, compaction of half-free blocks (bookkeeping). |
| `cache/arena.py` | `ArenaCache`: the paged mixed-precision GPU cache (page tables, SM-aware split work lists, append, read, in-place demotion of one layer or of several layers in one kernel launch, compaction, accounting). |

### GPU kernels (`kernels/`, Triton)

| File | Purpose |
|---|---|
| `kernels/decode.py` | Decode-attention kernel specialised per (content bits, RoPE bits, `HAS_TAIL`) with IEEE-754 FP16 magic-bias de-quantisation, 2-D merge kernel, append kernel. |
| `kernels/convert.py` | Single-pass coalesced in-place encode (bfloat16 -> codes + scales) and truncate (codes -> fewer bits) kernels using register `tl.split` and `tl.debug_barrier()`. |
| `kernels/ops.py` | Fused Triton `RMSNorm` (preserving DeepSeek-V2 cast-before-gain semantics) and `apply_rope` kernels to reduce eager decode launch overhead. |
| `kernels/warmup.py` | Compiles every kernel variant once (all 16 precision pairs, `HAS_TAIL` variants, and the conversions) so that no timed run contains a compilation. |
| `kernels/__init__.py` | Pins the Triton floating-point contraction setting the kernels were validated with. |

### Deciding precision (`calib/`, `policy/`)

| File | Purpose |
|---|---|
| `calib/sensitivity.py` | Measures the loss increase per (layer, path, bits) and per level (all layers of a path at one width), each against a null read; additivity check; converts plans into read specifications. |
| `policy/plan.py` | `Plan`, `CacheGeometry`, `SensitivityTable` with the pooled estimates the allocators use (random-effects shrinkage per group of entries, mean fixed by the measured level); exact static allocation; the demotion ladder. |
| `policy/controller.py` | `PrecisionController`: ageing, pressure response, hysteresis; also implements all static policies. |

### Serving (`serve/`)

| File | Purpose |
|---|---|
| `serve/workload.py` | Request streams (Poisson arrivals, prompts cut from documents) and budget traces. |
| `serve/engine.py` | Continuous-batching engine with a measured virtual clock, admission, pre-emption, teacher forcing. |
| `serve/metrics.py` | Percentiles and the summary of a run: inter-token, first-token, end-to-end and per-token latencies, share of stalled tokens, loss, pre-emptions. |

### Evaluation and data (`eval/`, `data/`, `bench/`, `utils/`)

| File | Purpose |
|---|---|
| `eval/configs.py` | Registry of the cache configurations that are compared (ours, baselines, ablations). |
| `eval/ppl.py` | Per-token losses of text windows; paired comparison with the exact cache. |
| `eval/generate.py` | Greedy generation through a quantised cache; storage rules for page-granular plans and token-granular baselines. |
| `data/text.py` | Tokeniser wrapper, WikiText-103 articles and windows (with a disk cache). |
| `data/longbench.py` | LongBench-E loading, prompts, truncation, English metrics. |
| `bench/kernel_latency.py` | Builds caches of a given size and precision and times the read. |
| `utils/env.py` | Records GPU, driver, library versions and git commit. |
| `utils/run.py` | Model loading, result writing (`MLAKV_RESULTS` redirects the output directory), the random smoke-test model. |
| `utils/reference.py` | Imports the unmodified reference implementation from `third_party/deepseek_v2` and loads a released checkpoint into it; used by the tests and by `experiments/reference_check.py` only. |

## `experiments/` - one script per result

| Script | Produces |
|---|---|
| `reference_check.py` | `results/reference_check_<model>.csv`: logits and losses of the released checkpoint on real text, compared with the reference implementation in float32: our model in float32 (decompressed and latent attention), our model in bfloat16, and the reference itself in bfloat16. |
| `kernel_latency.py` | `results/kernel_latency_<gpu>_g<G>.csv`: read latency versus context, batch and precision. |
| `conversion_cost.py` | `results/conversion_cost_<gpu>.csv`: cost of every demotion, kernel and host part. |
| `e2e_decode.py` | `results/e2e_decode_<model>_<gpu>.csv`: full decode-step latency (median, 95th percentile), and in a second, synchronised timing the share of the cache read; optionally profiler traces of three decode steps in `results/traces/` (Chrome trace and per-operation summary), recorded after all timings. |
| `calibrate.py` | `results/sensitivity_*.json`, `estimates_*.csv` (entries next to the pooled estimates), `ladder_*.csv`, `additivity_*.csv`. |
| `estimator_check.py` | `results/estimator_check_*.csv`: the ladders of four ways to read the sensitivity table, measured on held-out training text (the check that decided how the allocators read it). |
| `codec_study.py` | `results/codec_study_<model>.csv`, `..._latents.csv`: design study of the storage format in simulation - rounding rule, group size and basis of the content latent; statistics of the latents per layer. |
| `attention_shift.py` | `results/attention_shift_<model>.csv`: what a candidate format does to the attention of each layer (divergence of the attention distribution, attention mass moved to or from the quantised tokens, change of the layer output). |
| `static_quality.py` | `results/static_quality_*.csv`: perplexity of every fixed configuration on WikiText-103 test. |
| `longbench_eval.py` | `results/longbench_*.csv` and predictions; continues an interrupted run. |
| `serving.py` | `results/serving_*.csv`, timelines and per-token data: the dynamic experiment; saves after every run and continues an interrupted experiment. |
| `make_figures.py` | Every figure of the report from the files above; it draws the system overview (a schematic) and a figure for each result file it finds (kernel latency and conversion cost per GPU, static quality per model, serving per model and budget trace). |
| `make_tables.py` | The tables of the report as LaTeX files in `paper/tables/` (fixed plans and baselines, serving policies, LongBench-E by length), from the same result files. |

## `scripts/`

| Script | Purpose |
|---|---|
| `download.py` | Fetches a checkpoint at its pinned revision with `curl` and verifies the SHA-256 of every large file (standard library only). |
| `check_checkpoint.py` | Compares the tensor names and shapes of a downloaded checkpoint with the model definition from the safetensors headers alone (no weights are loaded, no GPU). |
| `prepare_data.py` | Downloads WikiText-103 and LongBench and writes the tokenised WikiText splits to `data/cache/`, so that the experiments run without network access. |
| `train_small.py` | Trains the small MLA model on WikiText-103. |
| `fit_basis.py` | Builds the latent basis of a checkpoint and stores it next to the weights (`latent_basis.pt`); every experiment that loads the checkpoint then uses it. |
| `slurm/common.sh` | Shared part of the pipelines: environment, `stage` (own log, exit code recorded, marker when finished, lock while it runs), `need` (skip a stage whose input is missing), `after` (skip a stage until another stage has finished), `finish` (summary, optional further pass over unfinished stages); `ONLY` and `FORCE` select and repeat single stages. |
| `slurm/main.sh` | Main pipeline on DeepSeek-V2-Lite: tests, reference check, calibration, static quality, serving under four budget traces. |
| `slurm/side.sh` | Second pipeline: kernel and conversion benchmarks, full decode step, LongBench with the chat model, training and evaluation of the small model. |
| `slurm/smoke.sh` | Every script once with tiny settings; output in `results/smoke/`. |
| `slurm/submit_wrapper.sh` | Slurm entry point (resources, account); starts a pipeline only if it was released with a `READY_<pipeline>` file. |

## `tests/` (run with `make test`)

| File | What it establishes |
|---|---|
| `conftest.py` | Builds the reference model and ours with identical weights (the reference files are imported through `mlakv/utils/reference.py`). |
| `test_model_equivalence.py` | Our model equals the Hugging Face reference; latent path equals decompressed path. |
| `test_codecs.py` | Error bounds, the nesting property, packing layout, baseline quantisers, byte accounting. |
| `test_reference_cache.py` | Incremental decode equals the full forward; demoted decode equals the simulation. |
| `test_allocator.py` | Tiling, coalescing, budget, bulk allocation, in-place shrinking, compaction. |
| `test_arena_cache.py` (GPU) | GPU storage bit-identical to the reference for every precision pair; kernel outputs within operand-rounding tolerance. |
| `test_end_to_end_gpu.py` (GPU) | Whole model through kernels, reference cache and simulation; the engine on the GPU cache. |
| `test_policy.py` | Static allocation equals brute force; ladder is nested, monotone and optimal on convex tables; pooled estimates (no selection of lucky layers, real differences and clear outliers kept, levels fix the mean). |
| `test_controller_engine.py` | Calibration shortcuts, controller behaviour, engine losses equal the simulation, pre-emption versus adaptation. |
| `test_generate.py` | Greedy generation through exact and quantised caches. |
| `test_longbench_metrics.py` | LongBench metrics and prompt construction. |
| `test_training_forward.py` | Training forward equals inference; checkpoint round trip. |
| `test_basis.py` | The model computes the same function in any latent basis; the cache holds the transformed entries; baseline codecs applied in the reference basis; basis file round trip. |

## `third_party/`

| Path | Content |
|---|---|
| `third_party/README.md` | Sources, revisions, checksums, licences. |
| `third_party/deepseek_v2/` | Unmodified reference model code of DeepSeek-V2-Lite (test oracle). |
| `third_party/longbench/` | Unmodified LongBench prompt templates, generation limits and reference scripts. |
