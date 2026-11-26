"""Record the hardware and software an experiment ran on.

Every result file in ``results/`` is accompanied by the dictionary produced
here, so that a number can always be traced to a GPU model, driver, library
versions and the exact source revision.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def environment() -> dict:
    """Hardware/software description of the current process."""
    import torch

    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    repo = Path(__file__).resolve().parents[3]
    info["git_commit"] = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    # Tracked files only: freshly written result files do not make the code "dirty".
    info["git_dirty"] = bool(
        # Result and figure files are tracked and rewritten by the experiments
        # themselves; only changes to code and documents make a run "dirty".
        _run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no",
              "--", ".", ":!results", ":!figures"])
    )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_gib"] = round(props.total_memory / 2**30, 1)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["gpu_sm_count"] = props.multi_processor_count
        info["nvidia_driver"] = _run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ).splitlines()[0:1]
    return info


def write_environment(path: str | Path) -> dict:
    info = environment()
    Path(path).write_text(json.dumps(info, indent=2) + "\n")
    return info


def gpu_tag() -> str:
    """Short, file-name friendly GPU name, e.g. ``rtx5060ti`` or ``h20``."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0).lower()
    for drop in ("nvidia", "geforce", "tesla", " ", "-"):
        name = name.replace(drop, "")
    return name
