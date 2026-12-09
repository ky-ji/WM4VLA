#!/usr/bin/env python3
"""Resolve and fail-closed validate the paper MetaWorld Cosmos config.

The launchers pass the exact same override vector to this tool and to the
distributed trainer.  This produces a durable resolved YAML before any GPU
worker is started and rejects every scientific field that differs from the
explicit expected-protocol environment contract.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


SCHEMA_VERSION = 1
REQUIRED_GROUPS = frozenset(
    {
        "optimizer",
        "scheduler",
        "ema",
        "precision",
        "frequencies",
        "guidance",
        "noise",
        "delay_curriculum",
        "seeds",
    }
)


class ConfigContractError(RuntimeError):
    """Raised when the resolved training config is not the declared protocol."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_normalized(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return f"{module}.{name}"
    return str(value)


def _resolve_dotted(config: Any, dotted_path: str) -> Any:
    current = config
    for component in dotted_path.split("."):
        if not component:
            raise ConfigContractError(f"Invalid empty config path component: {dotted_path!r}")
        try:
            current = current[component]
        except (KeyError, TypeError, IndexError):
            try:
                current = getattr(current, component)
            except AttributeError as exc:
                raise ConfigContractError(
                    f"Expected protocol field is absent from resolved config: {dotted_path}"
                ) from exc
    return _normalized(current)


def validate_absent_paths(config: Any, paths: list[str]) -> list[str]:
    if len(paths) != len(set(paths)):
        raise ConfigContractError(f"Duplicate expected-absent config paths: {paths}")
    for path in paths:
        if not isinstance(path, str) or not path or any(
            not component for component in path.split(".")
        ):
            raise ConfigContractError(f"Invalid expected-absent config path: {path!r}")
        try:
            _resolve_dotted(config, path)
        except ConfigContractError:
            continue
        raise ConfigContractError(
            f"Protocol-forbidden config field is present after resolution: {path}"
        )
    return sorted(paths)


def parse_expected_groups(items: list[str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for item in items:
        if "=" not in item:
            raise ConfigContractError(
                f"Expected group must be NAME=JSON_OBJECT, got {item!r}"
            )
        group, raw_payload = item.split("=", 1)
        if group in groups:
            raise ConfigContractError(f"Duplicate expected protocol group: {group}")
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise ConfigContractError(
                f"Expected protocol group {group!r} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, dict) or not payload:
            raise ConfigContractError(
                f"Expected protocol group {group!r} must be a non-empty JSON object"
            )
        for path in payload:
            if not isinstance(path, str) or not path:
                raise ConfigContractError(
                    f"Expected protocol group {group!r} contains an invalid config path"
                )
        groups[group] = payload

    missing = sorted(REQUIRED_GROUPS - groups.keys())
    extra = sorted(groups.keys() - REQUIRED_GROUPS)
    if missing or extra:
        raise ConfigContractError(
            f"Expected protocol groups must be exactly {sorted(REQUIRED_GROUPS)}; "
            f"missing={missing}, extra={extra}"
        )
    return groups


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, float) and isinstance(expected, (int, float)):
        return math.isclose(actual, float(expected), rel_tol=1e-13, abs_tol=0.0)
    if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        return all(_values_equal(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        return all(_values_equal(actual[key], expected[key]) for key in actual)
    return actual == expected


def validate_expected_groups(
    config: Any,
    groups: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    seen_paths: set[str] = set()
    for group in sorted(groups):
        resolved[group] = {}
        for path, expected in sorted(groups[group].items()):
            if path in seen_paths:
                raise ConfigContractError(
                    f"Resolved config path appears in multiple protocol groups: {path}"
                )
            seen_paths.add(path)
            actual = _resolve_dotted(config, path)
            normalized_expected = _normalized(expected)
            if not _values_equal(actual, normalized_expected):
                raise ConfigContractError(
                    f"Protocol mismatch for {group}.{path}: "
                    f"resolved={actual!r}, expected={normalized_expected!r}"
                )
            resolved[group][path] = actual
    return resolved


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _save_resolved_yaml(config: Any, output: Path) -> None:
    from cosmos_predict2._src.imaginaire.lazy_config.lazy import LazyConfig

    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".yaml", dir=output.parent
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        LazyConfig.save_yaml(config, str(temporary))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def resolve(args: argparse.Namespace) -> None:
    groups = parse_expected_groups(args.expected_group)
    override_vector = list(args.overrides)
    if override_vector[:1] != ["--"]:
        raise ConfigContractError(
            "Hydra config overrides must begin with the required '--' separator"
        )
    hydra_overrides = override_vector[1:]

    from cosmos_predict2._src.imaginaire.utils.config_helper import (
        get_config_module,
        override,
    )

    config_module = get_config_module(args.config)
    config = importlib.import_module(config_module).make_config()
    config = override(config, override_vector)
    config.validate()
    resolved_values = validate_expected_groups(config, groups)
    absent_paths = validate_absent_paths(config, args.expected_absent)

    output = Path(args.output).expanduser().resolve()
    report_path = Path(args.report).expanduser().resolve()
    _save_resolved_yaml(config, output)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "validated",
        "stage": args.stage,
        "resolved_config_path": str(output),
        "resolved_config_sha256": sha256_file(output),
        "expected_groups": groups,
        "expected_groups_sha256": hashlib.sha256(
            json.dumps(groups, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "resolved_values": resolved_values,
        "validated_absent_paths": absent_paths,
        "overrides": hydra_overrides,
        "overrides_sha256": hashlib.sha256(
            json.dumps(hydra_overrides, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    _atomic_json(report_path, report)
    print(
        f"[config-contract] {args.stage} validated "
        f"config={output} sha256={report['resolved_config_sha256']} report={report_path}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("teacher", "dmd2"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--expected-group", action="append", default=[])
    parser.add_argument("--expected-absent", action="append", default=[])
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        resolve(args)
    except ConfigContractError as exc:
        print(f"config contract error: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
