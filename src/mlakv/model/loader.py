"""Load DeepSeek-V2 style checkpoints into :class:`~mlakv.model.transformer.MLATransformer`.

The released checkpoints use the parameter names of the Hugging Face reference
model.  Ours are identical except for two things:

1. the reference wraps the decoder in a ``model.`` prefix (``model.layers.0...``);
2. the reference stores every routed expert as three separate matrices
   (``mlp.experts.<e>.{gate,up,down}_proj.weight``) whereas
   :class:`~mlakv.model.layers.MoE` keeps them stacked, with the down projection
   transposed (see that class for the reason).  The router matrix
   ``mlp.gate.weight`` becomes ``mlp.gate_weight``.

:func:`load_checkpoint` streams the safetensors shards straight onto the target
device and copies tensor by tensor, so that the 31 GB of DeepSeek-V2-Lite never
exist twice in memory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Iterator

import torch

from mlakv.config import MLAConfig
from mlakv.model.transformer import MLATransformer

# model.layers.<i>.mlp.experts.<e>.<gate|up|down>_proj.weight
_EXPERT_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
_ROUTER_RE = re.compile(r"^layers\.(\d+)\.mlp\.gate\.weight$")


@torch.no_grad()
def copy_reference_weights(
    model: MLATransformer, named_tensors: Iterable[tuple[str, torch.Tensor]]
) -> set[str]:
    """Copy tensors named as in the reference checkpoint into ``model``.

    Returns the set of *our* parameter names that were written, with one entry
    per expert slice for the stacked expert tensors (``...w_gate[3]``), so that
    the caller can verify that nothing was missed.
    """
    params = dict(model.named_parameters())
    written: set[str] = set()
    for name, tensor in named_tensors:
        name = name.removeprefix("model.")
        if m := _EXPERT_RE.match(name):
            layer, expert, kind = int(m.group(1)), int(m.group(2)), m.group(3)
            target_name = f"layers.{layer}.mlp." + {
                "gate": "w_gate",
                "up": "w_up",
                "down": "w_down_t",
            }[kind]
            target = params[target_name][expert]
            # The down projection is stored transposed: [I, D] instead of [D, I].
            source = tensor.T if kind == "down" else tensor
            target.copy_(source.to(device=target.device, dtype=target.dtype))
            written.add(f"{target_name}[{expert}]")
            continue
        if m := _ROUTER_RE.match(name):
            name = f"layers.{m.group(1)}.mlp.gate_weight"
        if name not in params:
            raise KeyError(f"checkpoint tensor {name!r} has no counterpart in the model")
        target = params[name]
        if target.shape != tensor.shape:
            raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(target.shape)}")
        target.copy_(tensor.to(device=target.device, dtype=target.dtype))
        written.add(name)
    return written


def expected_parameter_names(model: MLATransformer) -> set[str]:
    """Names :func:`copy_reference_weights` must report for a complete load."""
    names: set[str] = set()
    for name, p in model.named_parameters():
        if name.endswith(("mlp.w_gate", "mlp.w_up", "mlp.w_down_t")):
            names.update(f"{name}[{e}]" for e in range(p.shape[0]))
        else:
            names.add(name)
    if model.config.tie_word_embeddings:
        names.discard("lm_head.weight")
    return names


def _iter_safetensors(directory: Path, device: str | torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` from all safetensors shards in ``directory``."""
    from safetensors.torch import load_file

    index = directory / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in directory.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no safetensors files in {directory}")
    for shard in shards:
        tensors = load_file(str(directory / shard), device=str(device))
        yield from tensors.items()
        del tensors


def load_checkpoint(
    directory: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> MLATransformer:
    """Build the model described by ``directory/config.json`` and load its weights.

    ``directory`` is a local copy of a Hugging Face model repository (for
    example ``deepseek-ai/DeepSeek-V2-Lite``) or a directory written by
    :func:`save_checkpoint`.
    """
    directory = Path(directory)
    config = MLAConfig.from_json(directory / "config.json")
    model = MLATransformer(config, device=device, dtype=dtype)
    model.eval().requires_grad_(False)
    written = copy_reference_weights(model, _iter_safetensors(directory, device))
    missing = expected_parameter_names(model) - written
    if missing:
        raise RuntimeError(f"{len(missing)} parameters were not found, e.g. {sorted(missing)[:5]}")
    return model


def reference_state_dict(model: MLATransformer) -> dict[str, torch.Tensor]:
    """Export the weights under the reference parameter names (inverse of loading)."""
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name == "lm_head.weight":
            out[name] = p.detach()
            continue
        if name.endswith("mlp.gate_weight"):
            out["model." + name.replace("mlp.gate_weight", "mlp.gate.weight")] = p.detach()
        elif name.endswith(("mlp.w_gate", "mlp.w_up", "mlp.w_down_t")):
            prefix, kind = name.rsplit(".", 1)
            proj = {"w_gate": "gate_proj", "w_up": "up_proj", "w_down_t": "down_proj"}[kind]
            for e in range(p.shape[0]):
                w = p[e].detach()
                out[f"model.{prefix}.experts.{e}.{proj}.weight"] = (
                    w.T.contiguous() if kind == "w_down_t" else w
                )
        else:
            out["model." + name] = p.detach()
    return out


def save_checkpoint(model: MLATransformer, directory: str | Path) -> None:
    """Write ``config.json`` and one safetensors file in the reference naming."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.config.to_json(directory / "config.json")
    state = {k: v.contiguous().cpu() for k, v in reference_state_dict(model).items()}
    if model.config.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    save_file(state, str(directory / "model.safetensors"))
