# Reproducing the results

Every number in the report comes from a CSV file in `results/`; every figure is
drawn from those files by one command:

```bash
make figures            # = uv run python experiments/make_figures.py
```

The rest of this document describes how the CSV files themselves are produced.

## 1. Environment

```bash
git clone https://github.com/Flowming-ai/mla-adaptive-precision.git
cd mla-adaptive-precision
uv sync                 # creates .venv with the versions pinned in uv.lock
make test               # 112 tests; the GPU tests are skipped without CUDA
```

Tested with Python 3.12, PyTorch 2.15.0 (CUDA 13.2 runtime), Triton 3.9.0 on
Linux. The kernels need a CUDA GPU with compute capability 7.5 or newer. Each
result file has a sibling `*_env.json` with the GPU model, driver, library
versions and git commit it was produced with.

## 2. Hardware used

| Purpose | GPU |
|---|---|
| Development, unit tests, kernel and conversion benchmarks (`*_rtx5060ti*`) | NVIDIA GeForce RTX 5060 Ti, 16 GB (sm_120) |
| Experiments with DeepSeek-V2-Lite | see `results/*_env.json` of the respective file |

DeepSeek-V2-Lite needs about 32 GB for its bfloat16 weights plus the cache; the
experiments with it require a GPU with at least 48 GB. Everything else,
including the full pipeline on the small model, fits a 16 GB card.

## 3. Models and data

```bash
uv run python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite --data
uv run python scripts/download.py --model deepseek-ai/DeepSeek-V2-Lite-Chat
# optional: the small model that fits a 16 GB GPU
uv run python scripts/train_small.py --tokenizer models/DeepSeek-V2-Lite --out models/mla-small
```

The checkpoint revision is pinned in `scripts/download.py`. Where
huggingface.co is not reachable, set `HF_ENDPOINT=https://hf-mirror.com`.

## 4. Experiments

Each script writes its CSV (and `_env.json`) into `results/`. `--help` lists
all options.

| Step | Command | Output |
|---|---|---|
| Read latency of the kernels | `make kernels` | `kernel_latency_<gpu>_g{512,64}.csv` |
| Cost of in-place demotion | `make conversion` | `conversion_cost_<gpu>.csv` |
| Full decode step | `uv run python experiments/e2e_decode.py --model models/DeepSeek-V2-Lite` | `e2e_decode_<model>_<gpu>.csv` |
| Calibration (training split) | `make calibrate` | `sensitivity_*.json`, `ladder_*.csv`, `additivity_*.csv` |
| Perplexity of fixed configurations (test split) | `make static` | `static_quality_*.csv` |
| LongBench-E by length bucket | `uv run python experiments/longbench_eval.py --model models/DeepSeek-V2-Lite-Chat` | `longbench_*.csv`, `*_preds.jsonl` |
| Serving under a changing budget | `make serving` | `serving_*.csv`, `*_timeline.csv`, `*_tokens.pt` |

All scripts accept `--model tiny-random`, a randomly initialised miniature
model, to check that a script runs end to end in seconds. Numbers obtained with
it are not measurements of anything.

## 5. Data splits

| Split | Used for |
|---|---|
| WikiText-103 train | calibration (sensitivity tables), training of the small model |
| WikiText-103 validation | choosing settings of our method |
| WikiText-103 test | every reported perplexity; text of the serving requests |
| LongBench-E | evaluation only |

## 6. Determinism

Quantisation, allocation and scheduling decisions are deterministic given the
seed. Wall-clock latencies vary from run to run; the serving experiment is
repeated over seeds and the kernel benchmarks report the median of at least 30
repetitions after warm-up.
