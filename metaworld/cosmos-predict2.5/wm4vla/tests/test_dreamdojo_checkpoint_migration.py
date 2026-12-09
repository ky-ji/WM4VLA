from __future__ import annotations

import pytest

from wm4vla.scripts.validate_dreamdojo_checkpoint import (
    audit_crossattn_migration_contract,
)


def _backbone() -> dict[str, tuple[int, ...]]:
    return {
        "crossattn_proj.0.weight": (1024, 100352),
        "x_embedder.proj.1.weight": (2048, 72),
        "blocks.0.cross_attn.q_proj.weight": (2048, 2048),
        "blocks.27.cross_attn.q_proj.weight": (2048, 2048),
        "blocks.12.self_attn.qkv.weight": (6144, 2048),
    }


def _legacy_source() -> dict[str, tuple[int, ...]]:
    return {
        **_backbone(),
        "action_embedder_B_D.fc1.weight": (8192, 1536),
        "action_embedder_B_D.fc2.weight": (2048, 8192),
        "action_embedder_B_3D.fc1.weight": (8192, 1536),
        "action_embedder_B_3D.fc2.weight": (6144, 8192),
    }


def _crossattn_target() -> dict[str, tuple[int, ...]]:
    return {
        **_backbone(),
        "action_position_embedding": (1, 6, 512),
        "action_slot_embedder.fc1.weight": (4096, 5),
        "action_context_proj.fc2.weight": (1024, 4096),
        "delay_embedder_B_D.fc2.weight": (2048, 8192),
        "delay_embedder_B_3D.fc2.weight": (6144, 8192),
    }


def test_migration_allows_only_declared_conditioning_replacement() -> None:
    report = audit_crossattn_migration_contract(
        _legacy_source(),
        _crossattn_target(),
        _legacy_source(),
    )

    assert report["status"] == "validated"
    assert report["exact_overlap_tensor_count"] == len(_backbone())
    assert len(report["new_conditioning_tensors"]) == 5
    assert len(report["discarded_legacy_action_tensors"]) == 4


def test_migration_rejects_missing_backbone_tensor() -> None:
    source = _legacy_source()
    del source["blocks.12.self_attn.qkv.weight"]

    with pytest.raises(RuntimeError, match="neither the complete"):
        audit_crossattn_migration_contract(
            source,
            _crossattn_target(),
            _legacy_source(),
        )


def test_migration_rejects_unexpected_nonlegacy_tensor() -> None:
    source = _legacy_source()
    source["unknown_adapter.weight"] = (4, 4)

    with pytest.raises(RuntimeError, match="neither the complete"):
        audit_crossattn_migration_contract(
            source,
            _crossattn_target(),
            _legacy_source(),
        )


def test_migration_rejects_backbone_shape_mismatch() -> None:
    source = _legacy_source()
    source["crossattn_proj.0.weight"] = (1024, 1024)

    with pytest.raises(RuntimeError, match="neither the complete"):
        audit_crossattn_migration_contract(
            source,
            _crossattn_target(),
            _legacy_source(),
        )


def test_migration_accepts_exact_crossattention_checkpoint() -> None:
    target = _crossattn_target()

    report = audit_crossattn_migration_contract(
        target,
        target,
        _legacy_source(),
    )

    assert report["source_mode"] == "exact_crossattn"
    assert report["new_conditioning_tensors"] == []
    assert report["discarded_legacy_action_tensors"] == []


@pytest.mark.parametrize(
    "removed",
    ["action_embedder_B_D.fc1.weight", "action_embedder_B_3D.fc2.weight"],
)
def test_migration_rejects_partial_legacy_action_contract(removed: str) -> None:
    source = _legacy_source()
    del source[removed]

    with pytest.raises(RuntimeError, match="neither the complete"):
        audit_crossattn_migration_contract(
            source,
            _crossattn_target(),
            _legacy_source(),
        )


def test_migration_rejects_actionless_checkpoint() -> None:
    with pytest.raises(RuntimeError, match="neither the complete"):
        audit_crossattn_migration_contract(
            _backbone(),
            _crossattn_target(),
            _legacy_source(),
        )
