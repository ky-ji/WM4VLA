from __future__ import annotations

import pytest

from wm4vla_rlinf.compat import require_exact_checkpoint_keys


def test_exact_checkpoint_keys_accepts_full_match():
    require_exact_checkpoint_keys([], [], "policy.pt")


def test_exact_checkpoint_keys_rejects_partial_load():
    with pytest.raises(RuntimeError, match=r"missing=1 .*unexpected=1"):
        require_exact_checkpoint_keys(
            ["model.layers.0.input_layernorm.weight"],
            ["model.layers.0.input_layernorm.dense.weight"],
            "policy.pt",
        )
