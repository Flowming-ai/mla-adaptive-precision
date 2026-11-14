# Reproducing the results

Every number in the report comes from a CSV file in `results/`; every figure
and table is produced from those files by one command:

```bash
make figures            # = experiments/make_figures.py (figures/) and experiments/make_tables.py (paper/tables/)
```

The rest of this document describes how the CSV files themselves are produced.

## 1. Environment

```bash
git clone https://github.com/Flowming-ai/mla-adaptive-precision.git
cd mla-adaptive-precision
uv sync                 # creates .venv with the versions pinned in uv.lock
make test               # 152 tests; the GPU tests are skipped without CUDA
```

Python 3.12, PyTorch 2.11.0 (CUDA 12.8 build), Triton 3.6.0, Linux. The CUDA
12.8 build is pinned because it supports both GPUs used here (compute
capabilities 9.0 and 12.0) and runs on NVIDIA drivers from version 570 on. The
kernels need a CUDA GPU with compute capability 7.5 or newer. Each result file
has a sibling `*_env.json` with the GPU model, driver, library versions and git
commit it was produced with.

## 2. Hardware used

| Purpose | GPU |
|---|---|
| Development, unit tests, kernel and conversion benchmarks (`*_rtx5060ti*`) | NVIDIA GeForce RTX 5060 Ti, 16 GB (sm_120), workstation |
| All experiments with DeepSeek-V2-Lite, training of the small model, kernel benchmarks (`*_h200*`) | one NVIDIA H200, 141 GB (sm_90), node of a Slurm cluster |

DeepSeek-V2-Lite needs about 32 GB for its bfloat16 weights plus the cache; the
experiments with it require a GPU with at least 48 GB, and the comparison with
the reference implementation in float32 (`experiments/reference_check.py`)
needs 80 GB. Everything else, including the full pipeline on the small model,
fits a 16 GB card.

## 3. Models and data

```bash
python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite
python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite-Chat      # LongBench only
python scripts/check_checkpoint.py models/DeepSeek-V2-Lite
uv run python scripts/prepare_data.py --tokenizer models/DeepSeek-V2-Lite --full-train
```

* `download.py` needs only the Python standard library and `curl`. It fetches
  the revision pinned in the script (`PINNED`), verifies the SHA-256 of every
  large file against the value published by the hub and writes the commit hash
  to `models/<name>/REVISION` when everything is in place. Where
  huggingface.co is not reachable, set `HF_ENDPOINT=https://hf-mirror.com`.
* `check_checkpoint.py` compares the tensor names and shapes in the
  safetensors headers with the model definition, without loading any weights
  (one second, no GPU).
* `prepare_data.py` downloads WikiText-103 (raw) and LongBench and tokenises
  WikiText once; the token files are cached under `data/cache/`. After this
  step no experiment needs network access (`HF_HUB_OFFLINE=1`).

| Checkpoint | Revision |
|---|---|
| `deepseek-ai/DeepSeek-V2-Lite` | `604d5664dddd88a0433dbae533b7fe9472482de0` |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | `85864749cd611b4353ce1decdb286193298f64c7` |

The small model is trained by the pipeline itself
(`scripts/train_small.py`, 89 M parameters, WikiText-103 training split,
windows of 4,096 tokens).

## 4. Experiments

Each script writes its CSV (and `_env.json`) into `results/`; the docstring at
the top of each script describes its output columns and options.

| Step | Command | Output |
|---|---|---|
| Released checkpoint versus the reference implementation | `experiments/reference_check.py --model models/DeepSeek-V2-Lite` | `reference_check_<model>.csv` |
| Read latency of the kernels | `make kernels` | `kernel_latency_<gpu>_g{512,64}.csv` |
| Cost of in-place demotion | `make conversion` | `conversion_cost_<gpu>.csv` |
| Full decode step | `experiments/e2e_decode.py --model models/DeepSeek-V2-Lite` | `e2e_decode_<model>_<gpu>.csv` |
| Calibration (training split) | `make calibrate` | `sensitivity_*.json`, `estimates_*.csv`, `ladder_*.csv`, `additivity_*.csv` |
| Choice of the estimator (training split, held-out windows) | `python experiments/estimator_check.py --model <dir> --content-group 0 --sensitivity results/sensitivity_<model>_g512.json` | `estimator_check_*.csv` |
| Design study of the storage format | `experiments/codec_study.py --model models/DeepSeek-V2-Lite` | `codec_study_<model>.csv`, `..._latents.csv` |
| Effect of the storage format on attention, per layer | `experiments/attention_shift.py --model models/DeepSeek-V2-Lite` | `attention_shift_<model>.csv` |
| Perplexity of fixed configurations (test split) | `make static` | `static_quality_*.csv` |
| LongBench-E by length bucket | `experiments/longbench_eval.py --model models/DeepSeek-V2-Lite-Chat` | `longbench_*.csv`, `*_preds.jsonl` |
| Serving under a changing budget | `make serving` | `serving_*.csv`, `*_timeline.csv` (and `*_state.pt`, `*_tokens.pt` for continuing a run; not published) |

All scripts accept `--model tiny-random`, a randomly initialised miniature
model, to check that a script runs end to end in seconds. Numbers obtained with
it are not measurements of anything.

### The pipelines

The exact sequence of commands behind the published files, with all options,
is in three shell scripts:

| Script | Content | GPU time (H200) |
|---|---|---|
| `scripts/slurm/main.sh` | tests, reference check, calibration, static quality and serving experiments on DeepSeek-V2-Lite | see `results/*_env.json` |
| `scripts/slurm/side.sh` | kernel and conversion benchmarks, full decode step, LongBench with the chat model, training and evaluation of the small model | |
| `scripts/slurm/smoke.sh` | every script once with tiny settings (about ten minutes); output in `results/smoke/`, never used as a measurement | |

```bash
# on a workstation
MLAKV_ROOT=/path/to/parent bash scripts/slurm/main.sh        # the repository is $MLAKV_ROOT/repo

# under Slurm (edit account and partition in the wrapper first)
PIPELINE=main sbatch --job-name=mla-main --time=20:00:00 scripts/slurm/submit_wrapper.sh
touch $MLAKV_ROOT/READY_main                                  # the job only starts the pipeline if this file exists
```

A pipeline is a list of stages. Each stage has its own log file
(`logs/<job>/<stage>.pass<n>.log`) and its exit code is appended to
`logs/<job>/status.txt`. A stage that ended with exit code 0 leaves a marker in
`done/<pipeline>.<generation>/` and is skipped when the pipeline runs again, so a job that
hit its time limit is simply resubmitted. The long experiments (serving,
LongBench) additionally save after every run and continue from there. A stage
is locked while a job runs it, so a second job submitted for the same pipeline
works on the remaining stages instead of repeating one; a job whose remaining
stages wait for a stage of the other job walks the list again every two
minutes instead of ending.  A single stage is
repeated with `FORCE=1 ONLY="<stage>"` in the environment of the pipeline (for
example after a correction to its script); the other stages are left alone.

## 5. Data splits

| Split | Used for |
|---|---|
| WikiText-103 train | calibration (sensitivity tables: first 400 articles), training of the small model |
| WikiText-103 validation | perplexity during training of the small model |
| WikiText-103 test | every reported perplexity; text of the serving requests |
| LongBench-E | evaluation only |

## 6. Determinism

Quantisation, allocation and scheduling decisions are deterministic given the
seed. Wall-clock latencies vary from run to run; the serving experiment is
repeated over seeds and the kernel benchmarks report the median of at least 30
repetitions after warm-up. In the serving experiment the arrival rate and the
period of the budget trace are derived from a service time that is measured
once at the start; the value is stored in the result file (`service_s`) and
re-used when an interrupted experiment is continued.

Losses are deterministic on one GPU model (repeated runs of the design studies
and of the static evaluation on the H200 gave identical numbers) but not across
GPU models (the same check on the H200 and on the RTX 5060 Ti differs), and not
between two code paths that form the same sums in another order: the model
computes in bfloat16, and such a change alone moves the mean loss of the test
split by about 0.0003 nats (the `null-read` row of every static table). A
reproduction on another GPU should agree with the published losses to within
that amount, not to the last digit.
