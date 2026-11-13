"""GPU kernels (Triton) for reading and converting the latent KV cache."""

import os

# Triton 3.9 contracts ``a * b + c`` into a fused multiply-add by default and
# announces that the default will flip in 3.10.  The kernels were validated
# with contraction enabled (the encode kernel is bit-identical to the host
# codec in this mode), so the setting is pinned instead of inherited.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
