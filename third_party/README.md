# Third-party files

Files in this directory are copied from other projects **without modification**.
They are not part of the `mlakv` package and are not imported at run time; the
test-suite loads them as an independent reference implementation ("oracle").

## `deepseek_v2/`

| File | Source | SHA-256 |
|---|---|---|
| `modeling_deepseek.py` | https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite, revision `604d5664dddd88a0433dbae533b7fe9472482de0` | `7d8e5221095286eea991137760893fd7ba52727c0b4ebf48ec09e8bc56b45b9c` |
| `configuration_deepseek.py` | same revision | `6de5e7445ab490a16482027b131d5bd6a003da9b58a182a11432115fac84ce59` |
| `config.json` | same revision | `f346286b0f1c8b044252fd54cb4fa78b9fab6472a6e8bebb9edfe03d414ea03d` |

License: both Python files carry the Apache License 2.0 notice
("Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team"), which is kept in
the files. The model *weights* of DeepSeek-V2-Lite are distributed by DeepSeek
under the DeepSeek Model License and are **not** included in this repository;
`scripts/download_model.py` fetches them from Hugging Face.

How the files are used: `tests/conftest.py` instantiates `DeepseekV2ForCausalLM`
with random weights and compares its logits with our own implementation in
`src/mlakv/model/` (see `tests/test_model_equivalence.py`). Our implementation
was written by reading these files; `docs/THIRD_PARTY.md` lists, class by class,
what was re-implemented, what was changed and why.

## `longbench/`

| File | Source |
|---|---|
| `dataset2prompt.json`, `dataset2maxlen.json` | https://github.com/THUDM/LongBench, commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`, `LongBench/config/` |
| `metrics.py`, `eval.py`, `pred.py` | same commit, `LongBench/` |

License: MIT ("Copyright (c) 2023 THU-KEG & Zhipu AI"). The two JSON files are
read at run time by `src/mlakv/data/longbench.py` (prompt templates and
generation limits). The three Python files are kept as the reference our
re-implemented English metrics follow; they are not imported, because
`metrics.py` requires `jieba`, `fuzzywuzzy` and `rouge` for tasks that are not
used here. The benchmark data itself is downloaded by `scripts/download.py`.
