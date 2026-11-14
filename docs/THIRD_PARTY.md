# Third-party code, models and data: what is used, where, and what was changed

This document answers three questions for every external source: **what** it is,
**which files** of this repository contain or depend on it, and **what we changed
and why**. Nothing from another project is modified in place: copied files sit
unmodified in `third_party/`, and everything under `src/mlakv/` was written for
this project.

## 1. Summary

| Source | Licence | How it enters this repository | Modified? |
|---|---|---|---|
| DeepSeek-V2-Lite reference model code (Hugging Face, revision `604d5664`) | Apache-2.0 (file headers) | `third_party/deepseek_v2/*.py`, `config.json`: copied verbatim, used as oracle in the tests and in `experiments/reference_check.py` | No |
| DeepSeek-V2-Lite / -Chat weights | DeepSeek Model Licence | downloaded by `scripts/download.py` into `models/` (not in the repository) | No |
| LongBench (THUDM, commit `2e00731f`) | MIT | `third_party/longbench/`: prompt templates and generation limits are read at run time; `metrics.py`, `eval.py`, `pred.py` kept as reference | No |
| LongBench data, WikiText-103 | MIT / CC BY-SA 3.0 | downloaded by `scripts/prepare_data.py` into `data/` (not in the repository) | No |
| PyTorch 2.11, Triton 3.6 | BSD-3 / MIT | libraries; all GPU kernels are written in Triton | No |
| `transformers`, `tokenizers`, `safetensors`, `datasets`, `huggingface_hub`, `numpy`, `pandas`, `matplotlib` | Apache-2.0 / BSD | libraries (`transformers` is needed only to instantiate the reference model) | No |

Exact versions are pinned in `uv.lock`; the hardware and library versions of
every result are stored next to it as `results/*_env.json`.

## 2. DeepSeek-V2 reference implementation

**Files.** `third_party/deepseek_v2/modeling_deepseek.py` (1,922 lines),
`configuration_deepseek.py`, `config.json`; SHA-256 sums in
`third_party/README.md`.

**Use.** The two Python files are imported, as they are, by
`src/mlakv/utils/reference.py`, and only for two comparisons:

* `tests/conftest.py` builds a miniature `DeepseekV2ForCausalLM` with random
  weights and copies the weights into our model;
  `tests/test_model_equivalence.py` then compares logits.
* `experiments/reference_check.py` loads the *released* checkpoint into the
  reference class with its own `from_pretrained` and into our model with our
  loader, and compares logits and losses on WikiText-103 text.

No result of this project is produced with the reference files.

**Why we did not use the reference model directly.** Its attention forward
(`DeepseekV2Attention.forward`, line 867) hands *decompressed* per-head keys and
values to the cache: `H * (d_n + d_r + d_v) = 5,120` numbers per token and
layer for DeepSeek-V2-Lite. The object of this project, the latent cache, holds
576 numbers (`d_c + d_r`). Quantising the reference cache would have studied a
different, nine times larger object.

**What we re-implemented, class by class.**

| Reference class / function | Our counterpart | What is different and why |
|---|---|---|
| `DeepseekV2RMSNorm` | `mlakv.model.layers.RMSNorm` | Same arithmetic (statistics in float32). Does not down-cast float64 inputs, so the tests can run in double precision. |
| `DeepseekV2YarnRotaryEmbedding`, `apply_rotary_pos_emb`, `yarn_*` | `mlakv.model.rope` | Same frequencies, same de-interleaving of pairs, same table scaling. Tables are cached per dtype and can be indexed with a known maximum position, which avoids one GPU synchronisation per layer and step. |
| `DeepseekV2MLP` | `mlakv.model.layers.MLP` | Unchanged. |
| `MoEGate`, `DeepseekV2MoE` (`moe_infer`) | `mlakv.model.layers.MoE` | Expert weights are stored as three stacked tensors instead of 64 `nn.Linear` triples; the down projection is stored transposed. Two execution paths: `grouped` (the reference algorithm) and `dense` (three matrix products, used for the few tokens of a decode step). Reason: the reference loop issues about 200 kernel launches per layer for a decode step, which would hide the attention cost this project measures. Training-only code (auxiliary loss, expert parallelism) is omitted. |
| `DeepseekV2Attention` | `mlakv.model.mla.MLAAttention`, `latent_attention` | The central change. `forward_reference` repeats the reference computation (decompressed keys/values) and serves as oracle. The production path is the *absorbed* form: `project` returns absorbed queries and the cache entries `(c, k^R)`, a cache backend computes the latent-space output, `output` applies `W_UV` and `o_proj`. The softmax temperature is folded into the queries. Scores are accumulated in float32. |
| `DeepseekV2DecoderLayer`, `DeepseekV2Model`, `DeepseekV2ForCausalLM` | `mlakv.model.transformer` | Same block structure. Adds `step` (incremental execution against a cache backend), a teacher-forced forward with per-layer read specifications, and restart from a saved layer input (used by the calibration). Generation utilities, attention masks for padding, and the Hugging Face cache classes are not needed and not reproduced. |
| - | `mlakv.model.basis`, `MLAAttention.set_basis` | New: the cache entries can be kept in another basis (a rotation of the content latent with the inverse folded into `W_UK` and `W_UV`, a rotation of the rotated RoPE key undone on the query). The function of the model is unchanged (tested in float64 and, with the released weights, against the reference implementation); the weights of the checkpoint are not modified, the folded matrices are derived when the model is loaded. |
| checkpoint loading (`from_pretrained`) | `mlakv.model.loader` | Streams safetensors shards directly to the GPU in bfloat16 and maps the reference parameter names to ours (stacked experts). |

**Evidence that the re-implementation is faithful**
(`tests/test_model_equivalence.py`, float64 on CPU):

* decompressed path vs. reference: maximum logit error `2.0e-5` on logits of
  scale 11; the reference itself computes RMSNorm statistics, router scores and
  the attention softmax in float32;
* when our model repeats those float32 steps, its logits are **bit-identical**
  to the reference;
* absorbed (latent-cache) path vs. our decompressed path: `1.4e-13`;
* dense vs. grouped MoE: `1.1e-14`.

The same comparison with the released weights of DeepSeek-V2-Lite on real text
is in `results/reference_check_deepseek-v2-lite.csv`
(`experiments/reference_check.py`); `scripts/check_checkpoint.py` verifies that
all 5,291 tensors of the checkpoint (15.7 billion values) have a counterpart of
the same shape in our model and vice versa.

## 3. LongBench

**Files.** `third_party/longbench/dataset2prompt.json` and
`dataset2maxlen.json` are read by `mlakv/data/longbench.py`. `metrics.py`,
`eval.py` and `pred.py` are kept for reference.

**What we re-implemented and why.** `mlakv/data/longbench.py` contains the
English metrics (`qa_f1_score`, `retrieval_score`, `classification_score`,
`normalize_answer`), the middle truncation of long prompts and the first-line
rule of `eval.py`. The reference `metrics.py` imports `jieba`, `fuzzywuzzy` and
`rouge` at module level for tasks we do not run (Chinese, code, summarisation),
so importing it would add three dependencies for nothing. The functions follow
the reference formulas line by line and are checked against hand-computed
values in `tests/test_longbench_metrics.py`.

**Deviation from the reference pipeline.** The reference decodes with the
Hugging Face `generate`; we decode greedily through our cache
(`mlakv/eval/generate.py`). Tasks: seven English tasks with short answers
(`hotpotqa`, `2wikimqa`, `multifieldqa_en`, `qasper`, `triviaqa`,
`passage_retrieval_en`, `trec`), a fixed number of samples per length bucket.

## 4. Methods from the literature that are re-implemented

No code was copied for these; the implementations were written from the papers.

| Method | What we implement | Where | What we do **not** reproduce |
|---|---|---|---|
| SnapMLA (Zhang et al., arXiv:2602.10718) | The cache *format*: content latent as per-token scaled FP8 (E4M3), RoPE key in bfloat16 | `quant/codecs.py` (`FP8E4M3`), `eval/configs.py` (`snapmla`) | Its Hopper FP8 kernels (the repository `meituan-longcat/SGLang-FluentLLM` targets Hopper GPUs only) and its FP8 quantisation of the softmax weights. Our numbers for this format therefore measure cache-format quality and bytes, not SnapMLA's speed. |
| QuantMLA (Su et al., arXiv:2609.36760) | The quantiser of its Appendix C.4 (per-token asymmetric affine, group 64, Eqs. 35-36) and its protection policy (4 sink tokens + 128 recent tokens exact) | `quant/codecs.py` (`AffineInt`), `eval/generate.py` (`TokenWindowRule`), `eval/configs.py` (`quantmla-rtn-*`; `quarot-*` = its QuaRot adaptation, Appendix D.2: Hadamard rotation of the normalised content latent and of the rotated RoPE key) | The learned rotations and scalings (code not released at the time of writing). The corresponding rows in the QuantMLA paper are the ones labelled "RTN". |
| KIVI (Liu et al., ICML 2024) | The ideas of group-wise scales and of an exact window of recent tokens | `quant/codecs.py`, `policy/controller.py` | KIVI's per-channel key quantisation (the MLA latent is both key and value, and per-channel groups need buffering of unquantised tokens). |
| Static layer-wise allocation (as in KVTuner, ICML 2025, and MultiAlloc, arXiv:2610.18642) | Exact minimiser of additive sensitivity under a byte budget | `policy/plan.py` (`optimal_static_plan`) | Their search procedures; we use the stronger exact dynamic programme on directly measured loss increases. |
| vLLM / PagedAttention (Kwon et al., SOSP 2023) | Paged cache with block tables; FIFO admission and pre-empt-and-recompute of the most recently admitted request | `cache/arena.py`, `serve/engine.py` | vLLM itself is not used. |
| Online softmax (Milakov & Gimelshein, 2018), split-and-merge decoding (as in FlashAttention's decode kernels and FlashMLA) | Tile-wise softmax with running maximum; per-split partial outputs merged exactly | `kernels/decode.py` | FlashMLA's CUDA code; our kernels are written in Triton and run on any CUDA GPU. |
| Buddy allocation (Knowlton, 1965) | Power-of-two block allocator | `cache/allocator.py` | - |
| Random-effects pooling (DerSimonian & Laird, Controlled Clinical Trials 7(3), 1986), Cochran's test (Biometrics 10(1), 1954), Wilson-Hilferty quantile approximation (PNAS 17(12), 1931) | Moment estimate of the between-layer variance, shrinkage of the layer entries towards the mean of their path, test for any difference between layers | `policy/plan.py` (`random_effects`, `chi_square_quantile`, `SensitivityTable.pooled`) | No statistics library is used; the formulas are implemented from the papers and tested in `tests/test_policy.py`. |

## 5. Models and data

* **DeepSeek-V2-Lite** (`deepseek-ai/DeepSeek-V2-Lite`, 15.7 B parameters, MLA
  with `d_c = 512`, `d_r = 64`, 27 layers) is the main model. Its weights are
  used unchanged, in bfloat16. `-Chat` is used for LongBench.
* **Small MLA model** (`scripts/train_small.py`): trained by us on the
  WikiText-103 training split on windows of 4,096 tokens; same cache structure
  at a size that fits a 16 GB GPU. It is never evaluated on contexts longer
  than the windows it was trained on.
* **WikiText-103** (`Salesforce/wikitext`, raw): training split for calibration
  and for training the small model, validation split for monitoring that
  training, test split for every reported perplexity and for the text of the
  serving requests.
* **LongBench-E**: evaluation only.
