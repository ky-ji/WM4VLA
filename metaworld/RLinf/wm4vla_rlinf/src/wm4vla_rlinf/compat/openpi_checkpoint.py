from __future__ import annotations

import inspect
from collections.abc import Iterable


def require_pi05_transformers_replace() -> None:
    """Fail fast when OpenPI's adaptive RMSNorm patch is not installed."""
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

    parameters = inspect.signature(GemmaRMSNorm.__init__).parameters
    if "cond_dim" not in parameters:
        raise RuntimeError(
            "Pi0.5 requires OpenPI's transformers_replace patch, but the active "
            "GemmaRMSNorm has no cond_dim argument. Copy "
            "openpi/models_pytorch/transformers_replace/* into the active "
            "transformers package before loading this checkpoint."
        )


def require_exact_checkpoint_keys(
    missing_keys: Iterable[str],
    unexpected_keys: Iterable[str],
    checkpoint_path: str,
) -> None:
    """Reject silently partial policy loads, which produce invalid rollouts."""
    missing = sorted(str(key) for key in missing_keys)
    unexpected = sorted(str(key) for key in unexpected_keys)
    if not missing and not unexpected:
        return

    def preview(keys: list[str]) -> str:
        suffix = " ..." if len(keys) > 8 else ""
        return ", ".join(keys[:8]) + suffix

    raise RuntimeError(
        f"OpenPI checkpoint is incompatible with the active model: {checkpoint_path}. "
        f"missing={len(missing)} [{preview(missing)}]; "
        f"unexpected={len(unexpected)} [{preview(unexpected)}]."
    )
