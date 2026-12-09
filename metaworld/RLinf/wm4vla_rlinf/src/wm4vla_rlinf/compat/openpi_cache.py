"""Compatibility helpers for OpenPI and Transformers key/value caches."""

from __future__ import annotations

from typing import Any


def clone_mutable_kv_cache(cache: Any) -> Any:
    """Clone a mutable Transformers cache container without copying tensors.

    Transformers ``DynamicCache.update`` replaces entries in its own
    ``key_cache`` and ``value_cache`` lists with concatenated tensors. Creating
    the same cache type from its iterable therefore gives an independent pair
    of lists while retaining zero-copy references to the immutable prefix KV
    tensors. Unknown cache implementations are returned unchanged.

    Args:
        cache: A possible Transformers key/value cache.

    Returns:
        An independent cache container when the supported protocol is present.
    """
    if cache is None:
        return None
    if not all(hasattr(cache, name) for name in ("key_cache", "value_cache")):
        return cache
    try:
        return type(cache)(cache)
    except (TypeError, ValueError):
        return cache
