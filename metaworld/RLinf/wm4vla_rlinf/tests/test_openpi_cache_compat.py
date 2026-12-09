"""Tests for zero-copy OpenPI prefix-cache isolation."""

from __future__ import annotations

from wm4vla_rlinf.compat import clone_mutable_kv_cache


class _FakeTensor:
    pass


class _FakeDynamicCache:
    def __init__(self, cache_data=None):
        self.key_cache = []
        self.value_cache = []
        if cache_data is not None:
            for key, value in cache_data:
                self.key_cache.append(key)
                self.value_cache.append(value)

    def __iter__(self):
        return iter(zip(self.key_cache, self.value_cache))


def test_clone_mutable_kv_cache_copies_lists_but_reuses_tensor_objects():
    key = _FakeTensor()
    value = _FakeTensor()
    original = _FakeDynamicCache([(key, value)])

    cloned = clone_mutable_kv_cache(original)

    assert cloned is not original
    assert cloned.key_cache is not original.key_cache
    assert cloned.value_cache is not original.value_cache
    assert cloned.key_cache[0] is key
    assert cloned.value_cache[0] is value
    cloned.key_cache.append(_FakeTensor())
    assert len(original.key_cache) == 1


def test_clone_mutable_kv_cache_preserves_unknown_objects():
    value = object()

    assert clone_mutable_kv_cache(None) is None
    assert clone_mutable_kv_cache(value) is value
