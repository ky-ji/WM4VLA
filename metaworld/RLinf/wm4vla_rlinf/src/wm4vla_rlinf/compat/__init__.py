"""Runtime compatibility helpers for third-party WM4VLA dependencies."""

from wm4vla_rlinf.compat.openpi_cache import clone_mutable_kv_cache
from wm4vla_rlinf.compat.openpi_checkpoint import (
    require_exact_checkpoint_keys,
    require_pi05_transformers_replace,
)

__all__ = [
    "clone_mutable_kv_cache",
    "require_exact_checkpoint_keys",
    "require_pi05_transformers_replace",
]
