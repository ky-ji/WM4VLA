"""Fail closed on DreamDojo source and ActionChunk-to-cross-attention drift.

The foundation checkpoint is intentionally loaded without optimizer/trainer
state, so Cosmos uses a partial-load planner.  This preflight prevents that
planner from silently accepting an architecture drift: it compares every
regular/EMA network key and tensor shape against a network constructed on the
meta device.  It also audits the intentionally narrow migration from the old
ActionChunk model to DreamDojo's six-slot action cross-attention model.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader

from cosmos_predict2._src.imaginaire.lazy_config import instantiate
from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
    COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN,
    COSMOS_V1_2B_NET_MININET_ACTION_CHUNK,
)
from wm4vla.configs.wm_conditioning import (
    DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN,
    METAWORLD_ACTION_SLOT_DIM,
)


_NEW_CONDITIONING_PREFIXES = (
    "action_slot_embedder.",
    "action_position_embedding",
    "action_context_proj.",
    "action_context_norm.",
    "action_context_type_embedding",
    "action_context_pad_token",
    "delay_embedder_B_D.",
    "delay_embedder_B_3D.",
)
_OLD_ACTION_PREFIXES = (
    "action_embedder_B_D.",
    "action_embedder_B_3D.",
)


def _configured_network_state() -> dict[str, torch.Tensor]:
    config = copy.deepcopy(COSMOS_V1_2B_NET_MININET_ACTION_CHUNK)
    config.action_dim = 384
    config.temporal_compression_ratio = 4
    config.num_action_per_chunk = 4
    config.use_delay_scalar_conditioning = False
    config.use_crossattn_projection = True
    config.crossattn_proj_in_channels = 100352
    with torch.device("meta"):
        network = instantiate(config)
    return network.state_dict()


def _configured_crossattn_network_state() -> dict[str, torch.Tensor]:
    config = copy.deepcopy(COSMOS_V1_2B_NET_MININET_DREAMDOJO_CROSSATTN)
    config.action_dim = METAWORLD_ACTION_SLOT_DIM
    config.num_action_per_chunk = DREAMDOJO_METAWORLD_ACTION_CHUNK_LEN
    config.use_crossattn_projection = True
    config.crossattn_proj_in_channels = 100352
    with torch.device("meta"):
        network = instantiate(config)
    return network.state_dict()


def _tensor_shapes(metadata: object, prefix: str) -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {}
    state_dict_metadata = metadata.state_dict_metadata
    for full_key, value in state_dict_metadata.items():
        if not full_key.startswith(prefix):
            continue
        if not hasattr(value, "size"):
            raise RuntimeError(f"DCP entry is not tensor metadata: {full_key}")
        result[full_key.removeprefix(prefix)] = tuple(value.size)
    return result


def _has_allowed_prefix(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(key.startswith(prefix) for prefix in prefixes)


def audit_crossattn_migration_contract(
    source: dict[str, tuple[int, ...]],
    target: dict[str, tuple[int, ...]],
    legacy: dict[str, tuple[int, ...]],
) -> dict[str, object]:
    """Return a report or reject any drift outside the declared migration."""

    if source == target:
        source_mode = "exact_crossattn"
    elif source == legacy:
        source_mode = "exact_legacy_actionchunk"
    else:
        source_only = sorted(source.keys() - target.keys())
        target_only = sorted(target.keys() - source.keys())
        legacy_only = sorted(legacy.keys() - source.keys())
        raise RuntimeError(
            "initialization checkpoint is neither the complete configured "
            "legacy ActionChunk contract nor the complete cross-attention contract: "
            f"source_only_vs_target={source_only[:10]}, "
            f"target_only={target_only[:10]}, "
            f"missing_from_legacy={legacy_only[:10]}"
        )

    missing = sorted(target.keys() - source.keys())
    unexpected = sorted(source.keys() - target.keys())
    mismatched = sorted(
        key
        for key in target.keys() & source.keys()
        if target[key] != source[key]
    )
    forbidden_missing = [key for key in missing if not _has_allowed_prefix(key, _NEW_CONDITIONING_PREFIXES)]
    forbidden_unexpected = [key for key in unexpected if not _has_allowed_prefix(key, _OLD_ACTION_PREFIXES)]
    if forbidden_missing or forbidden_unexpected or mismatched:
        mismatch_details = [
            (key, source[key], target[key]) for key in mismatched[:10]
        ]
        raise RuntimeError(
            "DreamDojo ActionChunk-to-cross-attention migration contract drift: "
            f"forbidden_missing={forbidden_missing[:10]}, "
            f"forbidden_unexpected={forbidden_unexpected[:10]}, "
            f"shape_mismatches={mismatch_details}"
        )

    required_backbone = {
        "crossattn_proj.0.weight": (1024, 100352),
        "x_embedder.proj.1.weight": (2048, 72),
        "blocks.0.cross_attn.q_proj.weight": (2048, 2048),
        "blocks.27.cross_attn.q_proj.weight": (2048, 2048),
    }
    for key, shape in required_backbone.items():
        if source.get(key) != shape or target.get(key) != shape:
            raise RuntimeError(
                f"critical migration tensor {key} expected {shape}, "
                f"source={source.get(key)}, target={target.get(key)}"
            )

    overlap = sorted(target.keys() & source.keys())
    return {
        "schema_version": 1,
        "status": "validated",
        "source_mode": source_mode,
        "source_tensor_count": len(source),
        "target_tensor_count": len(target),
        "exact_overlap_tensor_count": len(overlap),
        "new_conditioning_tensors": missing,
        "discarded_legacy_action_tensors": unexpected,
        "shape_mismatches": [],
        "critical_backbone_tensors": required_backbone,
    }


def validate_crossattn_migration(
    checkpoint_root: Path,
    *,
    report_path: Path | None = None,
) -> dict[str, object]:
    model_dir = checkpoint_root / "model"
    metadata_path = model_dir / ".metadata"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing initialization DCP metadata: {metadata_path}")

    metadata = FileSystemReader(str(model_dir)).read_metadata()
    regular = _tensor_shapes(metadata, "net.")
    ema = _tensor_shapes(metadata, "net_ema.")
    other_keys = sorted(
        key
        for key in metadata.state_dict_metadata
        if not key.startswith("net.") and not key.startswith("net_ema.")
    )
    if other_keys:
        raise RuntimeError(f"unexpected initialization DCP keys: {other_keys[:10]}")
    if regular != ema:
        raise RuntimeError("initialization checkpoint regular/EMA key-shape contracts differ")

    target_state = _configured_crossattn_network_state()
    target = {key: tuple(value.shape) for key, value in target_state.items()}
    legacy_state = _configured_network_state()
    legacy = {key: tuple(value.shape) for key, value in legacy_state.items()}
    report = audit_crossattn_migration_contract(regular, target, legacy)
    report.update(
        {
            "source_checkpoint": str(checkpoint_root.resolve()),
            "source_metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "target_network": (
                "DreamDojoActionConditionedMinimalV1LVGDiT(action_dim=5,slots=6)"
            ),
            "regular_ema_contract_identical": True,
        }
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        "DreamDojo cross-attention migration verified: "
        f"overlap={report['exact_overlap_tensor_count']}, "
        f"new={len(report['new_conditioning_tensors'])}, "
        f"discarded={len(report['discarded_legacy_action_tensors'])}"
    )
    return report


def validate(checkpoint_root: Path) -> None:
    model_dir = checkpoint_root / "model"
    if not (model_dir / ".metadata").is_file():
        raise FileNotFoundError(f"missing DreamDojo DCP metadata: {model_dir / '.metadata'}")

    metadata = FileSystemReader(str(model_dir)).read_metadata()
    regular = _tensor_shapes(metadata, "net.")
    ema = _tensor_shapes(metadata, "net_ema.")
    expected_state = _configured_network_state()
    expected = {key: tuple(value.shape) for key, value in expected_state.items()}

    unexpected_prefixes = sorted(
        key
        for key in metadata.state_dict_metadata
        if not key.startswith("net.") and not key.startswith("net_ema.")
    )
    if unexpected_prefixes:
        raise RuntimeError(f"unexpected top-level DreamDojo DCP keys: {unexpected_prefixes[:10]}")
    if regular != ema:
        regular_only = sorted(regular.keys() - ema.keys())
        ema_only = sorted(ema.keys() - regular.keys())
        mismatched = sorted(key for key in regular.keys() & ema.keys() if regular[key] != ema[key])
        raise RuntimeError(
            "DreamDojo regular/EMA contracts differ: "
            f"regular_only={regular_only[:10]}, ema_only={ema_only[:10]}, "
            f"shape_mismatches={mismatched[:10]}"
        )
    if regular != expected:
        missing = sorted(expected.keys() - regular.keys())
        unexpected = sorted(regular.keys() - expected.keys())
        mismatched = sorted(key for key in expected.keys() & regular.keys() if expected[key] != regular[key])
        details = [(key, regular[key], expected[key]) for key in mismatched[:10]]
        raise RuntimeError(
            "configured DreamDojo network does not exactly match DCP: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}, shape_mismatches={details}"
        )

    critical = {
        "action_embedder_B_D.fc1.weight": (8192, 1536),
        "action_embedder_B_D.fc2.weight": (2048, 8192),
        "action_embedder_B_3D.fc1.weight": (8192, 1536),
        "action_embedder_B_3D.fc2.weight": (6144, 8192),
        "crossattn_proj.0.weight": (1024, 100352),
        "x_embedder.proj.1.weight": (2048, 72),
    }
    for key, shape in critical.items():
        if regular.get(key) != shape:
            raise RuntimeError(f"critical DreamDojo tensor {key} expected {shape}, got {regular.get(key)}")
    if any("delay_embedder_" in key for key in regular):
        raise RuntimeError("DreamDojo DCP unexpectedly contains WM4VLA delay-embedder weights")

    print(
        "DreamDojo DCP contract verified: "
        f"{len(regular)} net tensors + {len(ema)} net_ema tensors; all keys and shapes exact"
    )


def validate_cr1_embedding(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing DreamDojo CR1 embedding: {path}")
    embedding = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(embedding, torch.Tensor):
        raise TypeError(f"DreamDojo CR1 asset must contain one tensor, got {type(embedding)}")
    if tuple(embedding.shape) != (1, 512, 100352):
        raise RuntimeError(f"DreamDojo CR1 shape mismatch: {tuple(embedding.shape)}")
    if embedding.dtype != torch.bfloat16:
        raise RuntimeError(f"DreamDojo CR1 dtype mismatch: {embedding.dtype}")
    print("DreamDojo CR1 contract verified: shape=(1, 512, 100352), dtype=bfloat16")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--cr1-embedding", type=Path)
    parser.add_argument("--crossattn-migration", action="store_true")
    parser.add_argument("--migration-report", type=Path)
    args = parser.parse_args()
    if args.migration_report is not None and not args.crossattn_migration:
        parser.error("--migration-report requires --crossattn-migration")
    if args.crossattn_migration:
        validate_crossattn_migration(
            args.checkpoint_root,
            report_path=args.migration_report,
        )
    else:
        validate(args.checkpoint_root)
    if args.cr1_embedding is not None:
        validate_cr1_embedding(args.cr1_embedding)


if __name__ == "__main__":
    main()
