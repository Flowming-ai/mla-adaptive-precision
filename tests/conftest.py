"""Shared fixtures.

``reference_pair`` builds the same tiny DeepSeek-V2 model twice: once with the
unmodified Hugging Face reference class from ``third_party/deepseek_v2`` and
once with our :class:`mlakv.model.transformer.MLATransformer`, with identical
weights.  The equivalence tests run both in float64 on the CPU (see
``test_model_equivalence.py`` for the tolerances and why they differ).
"""

from __future__ import annotations

import pytest
import torch

from mlakv.config import MLAConfig, tiny_test_config
from mlakv.model.loader import copy_reference_weights, expected_parameter_names
from mlakv.model.transformer import MLATransformer
from mlakv.utils.reference import load_reference_module, reference_logits  # noqa: F401  (re-exported)


def pytest_collection_modifyitems(config, items):
    """Skip GPU tests on machines without CUDA instead of failing them."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def build_reference_pair(config: MLAConfig, seed: int = 0, dtype=torch.float64):
    """Return ``(reference_model, our_model)`` with identical random weights."""
    modeling, configuration = load_reference_module()
    hf_config = configuration.DeepseekV2Config(
        **config.to_dict(),
        num_key_value_heads=config.num_attention_heads,
        attention_dropout=0.0,
        use_cache=False,
        pad_token_id=None,
    )
    hf_config._attn_implementation = "eager"
    torch.manual_seed(seed)
    reference = modeling.DeepseekV2ForCausalLM(hf_config).to(dtype).eval()
    # Random RMSNorm gains (the default initialisation is all ones, which would
    # hide mistakes in how the gains are applied).
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.3 if p.ndim > 1 else 1.0)
    ours = MLATransformer(config).to(dtype).eval()
    written = copy_reference_weights(ours, reference.state_dict().items())
    assert written == expected_parameter_names(ours)
    return reference, ours


@pytest.fixture(scope="session")
def reference_pair():
    return build_reference_pair(tiny_test_config())


@pytest.fixture(scope="session")
def tiny_model(reference_pair):
    return reference_pair[1]
