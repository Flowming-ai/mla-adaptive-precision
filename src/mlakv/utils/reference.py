"""Access to the unmodified Hugging Face reference implementation of DeepSeek-V2.

The two files in ``third_party/deepseek_v2`` are the model code that DeepSeek
publishes next to its checkpoints.  This package never uses them to produce a
result; they only serve as the *oracle* our own model is compared with:

* in the unit tests, with a miniature model and random weights
  (``tests/test_model_equivalence.py``);
* in ``experiments/reference_check.py``, with the released checkpoint and real
  text.

The files are imported as they are, under a synthetic package name, because
``modeling_deepseek.py`` uses a relative import of its configuration module.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
REFERENCE_DIR = REPO / "third_party" / "deepseek_v2"
_PACKAGE = "deepseek_v2_reference"


def load_reference_module():
    """Import the vendored files; returns ``(modeling module, configuration module)``."""
    if _PACKAGE + ".modeling_deepseek" in sys.modules:
        return sys.modules[_PACKAGE + ".modeling_deepseek"], sys.modules[
            _PACKAGE + ".configuration_deepseek"
        ]
    pkg_spec = importlib.util.spec_from_loader(_PACKAGE, loader=None, is_package=True)
    pkg = importlib.util.module_from_spec(pkg_spec)
    pkg.__path__ = [str(REFERENCE_DIR)]
    sys.modules[_PACKAGE] = pkg
    modules = []
    for stem in ("configuration_deepseek", "modeling_deepseek"):
        spec = importlib.util.spec_from_file_location(
            f"{_PACKAGE}.{stem}", REFERENCE_DIR / f"{stem}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[1], modules[0]


@torch.no_grad()
def reference_logits(reference, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits of the reference model without its KV cache.

    The attention-mask helper of ``transformers`` builds the causal mask with
    ``torch.full(..., finfo(dtype).min)`` in the *default* dtype, which overflows
    for a float64 model; the default dtype is therefore switched for the call.
    """
    previous = torch.get_default_dtype()
    dtype = next(reference.parameters()).dtype
    torch.set_default_dtype(dtype if dtype in (torch.float32, torch.float64) else torch.float32)
    try:
        return reference(input_ids, use_cache=False).logits
    finally:
        torch.set_default_dtype(previous)


def load_reference_checkpoint(directory: str | Path, device: str | torch.device = "cuda",
                              dtype: torch.dtype = torch.float32):
    """Load a released checkpoint into the reference class with ``from_pretrained``.

    This is the loading path a user of the original repository takes, so it is
    independent of our own loader and of its translation of parameter names.
    ``float32`` is the default on purpose: it is the yardstick.  The reference
    stores its rotary tables in PyTorch's default dtype, which
    ``from_pretrained`` switches to the requested one, so a bfloat16 load also
    rounds the position encoding to bfloat16 - the model as it is normally run,
    which ``experiments/reference_check.py`` reports as a row of its own.
    """
    modeling, configuration = load_reference_module()
    config = configuration.DeepseekV2Config.from_pretrained(str(directory))
    config.use_cache = False
    model = modeling.DeepseekV2ForCausalLM.from_pretrained(
        str(directory), config=config, torch_dtype=dtype, attn_implementation="eager"
    )
    return model.to(device).eval().requires_grad_(False)
