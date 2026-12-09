from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rlinf.utils.wm4vla_runtime_contract import (
    validate_wm4vla_seed_contract,
    validate_wm4vla_worker_topology,
)


RLINF_ROOT = Path(__file__).resolve().parents[2]
LAUNCH_CONTRACT_PATH = (
    RLINF_ROOT / "examples/sft/wm4vla_canonical_launch_contract.py"
)
SPEC = importlib.util.spec_from_file_location(
    "wm4vla_canonical_launch_contract",
    LAUNCH_CONTRACT_PATH,
)
assert SPEC is not None and SPEC.loader is not None
launch_contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch_contract)


def _canonical_environment() -> dict[str, str]:
    return {
        **launch_contract.CANONICAL_ENVIRONMENT,
        "WM4VLA_SEED": "0",
        "PYTHONHASHSEED": "0",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
    }


def _canonical_arguments(environment: dict[str, str]) -> list[str]:
    arguments = []
    for key in sorted(launch_contract.REQUIRED_OVERRIDE_KEYS):
        if key == "runner.resume_dir":
            arguments.append("+runner.resume_dir=null")
            continue
        environment_name = launch_contract.MIRRORED_OVERRIDE_ENVIRONMENT.get(key)
        value = (
            environment[environment_name]
            if environment_name
            else launch_contract.FIXED_OVERRIDE_VALUES[key]
        )
        arguments.append(f"{key}={value}")
    return arguments


def _canonical_worker_config():
    return OmegaConf.create(
        {
            "actor": {
                "seed": 0,
                "model": {
                    "wm4vla_train": {
                        "enabled": True,
                        "canonical_mode": True,
                        "expected_world_size": 4,
                        "expected_gradient_accumulation": 1,
                    }
                },
            }
        }
    )


def test_closed_override_vector_accepts_the_root_orchestrator_shape():
    environment = _canonical_environment()
    arguments = _canonical_arguments(environment)

    parsed = launch_contract.validate_overrides(arguments, environment)

    assert set(parsed) == launch_contract.REQUIRED_OVERRIDE_KEYS
    assert parsed["actor.seed"] == "0"


def test_closed_override_vector_rejects_unapproved_hydra_science_override():
    environment = _canonical_environment()
    arguments = _canonical_arguments(environment)
    arguments.append("cluster.component_placement.actor=0-1")

    with pytest.raises(
        launch_contract.LaunchContractError,
        match="unapproved canonical Hydra override",
    ):
        launch_contract.validate_overrides(arguments, environment)


def test_closed_override_vector_rejects_seed_mismatch():
    environment = _canonical_environment()
    arguments = _canonical_arguments(environment)
    seed_index = next(
        index
        for index, argument in enumerate(arguments)
        if argument.startswith("actor.seed=")
    )
    arguments[seed_index] = "actor.seed=1"

    with pytest.raises(launch_contract.LaunchContractError, match="sealed WM4VLA_SEED"):
        launch_contract.validate_overrides(arguments, environment)


def test_closed_override_vector_rejects_allowlisted_value_drift():
    environment = _canonical_environment()
    arguments = _canonical_arguments(environment)
    learning_rate_index = next(
        index
        for index, argument in enumerate(arguments)
        if argument.startswith("actor.optim.lr=")
    )
    arguments[learning_rate_index] = "actor.optim.lr=0.001"

    with pytest.raises(
        launch_contract.LaunchContractError,
        match="canonical scientific override actor.optim.lr",
    ):
        launch_contract.validate_overrides(arguments, environment)


def test_closed_override_vector_rejects_missing_formal_argument():
    environment = _canonical_environment()
    arguments = _canonical_arguments(environment)
    arguments.pop()

    with pytest.raises(launch_contract.LaunchContractError, match="incomplete"):
        launch_contract.validate_overrides(arguments, environment)


def test_seed_contract_binds_actor_and_python_hash_seed(monkeypatch):
    cfg = _canonical_worker_config()
    monkeypatch.setenv("WM4VLA_SEED", "0")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    validate_wm4vla_seed_contract(cfg)

    cfg.actor.seed = 1
    with pytest.raises(ValueError, match="sealed launch seed"):
        validate_wm4vla_seed_contract(cfg)


def test_live_worker_topology_must_equal_declared_world_and_accumulation():
    cfg = _canonical_worker_config()
    validate_wm4vla_worker_topology(
        cfg,
        actual_world_size=4,
        actual_gradient_accumulation=1,
    )

    with pytest.raises(ValueError, match="live FSDP world size"):
        validate_wm4vla_worker_topology(
            cfg,
            actual_world_size=2,
            actual_gradient_accumulation=2,
        )
    with pytest.raises(ValueError, match="live gradient accumulation"):
        validate_wm4vla_worker_topology(
            cfg,
            actual_world_size=4,
            actual_gradient_accumulation=2,
        )


def test_noncanonical_worker_is_not_subject_to_wm4vla_topology_contract():
    cfg = _canonical_worker_config()
    cfg.actor.model.wm4vla_train.canonical_mode = False
    validate_wm4vla_worker_topology(
        cfg,
        actual_world_size=1,
        actual_gradient_accumulation=8,
    )
