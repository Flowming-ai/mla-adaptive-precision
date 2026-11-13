# Short commands for the common tasks.  Everything runs inside the locked uv environment.
PY := uv run python
MODEL ?= models/DeepSeek-V2-Lite

.PHONY: test test-cpu figures kernels conversion calibrate static serving

test:            ## all tests (GPU tests are skipped without CUDA)
	uv run pytest tests

test-cpu:        ## CPU-only tests
	CUDA_VISIBLE_DEVICES= uv run pytest tests

figures:         ## regenerate every figure and table from results/
	$(PY) experiments/make_figures.py
	$(PY) experiments/make_tables.py

kernels:         ## read latency sweep on the current GPU (both scale granularities)
	$(PY) experiments/kernel_latency.py --content-group 512 --tag _g512
	$(PY) experiments/kernel_latency.py --content-group 64 --tag _g64

conversion:      ## cost of in-place demotion on the current GPU
	$(PY) experiments/conversion_cost.py

calibrate:       ## sensitivity table, ladder and additivity check
	$(PY) experiments/calibrate.py --model $(MODEL) --content-group 0
	$(PY) experiments/calibrate.py --model $(MODEL) --content-group 64

static:          ## perplexity of all fixed configurations
	$(PY) experiments/static_quality.py --model $(MODEL) --content-group 0 \
	    --sensitivity results/sensitivity_$(shell basename $(MODEL) | tr A-Z a-z)_g512.json

serving:         ## dynamic experiment under a budget with periodic dips
	$(PY) experiments/serving.py --model $(MODEL) --trace dips \
	    --sensitivity results/sensitivity_$(shell basename $(MODEL) | tr A-Z a-z)_g512.json
