from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

RLINF_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = (
    RLINF_ROOT / "examples/sft/wm4vla_8gpu_equivalent_launch_contract.py"
)
SPEC = importlib.util.spec_from_file_location(
    "wm4vla_8gpu_equivalent_launch_contract",
    CONTRACT_PATH,
)
assert SPEC is not None and SPEC.loader is not None
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def _environment() -> dict[str, str]:
    return {
        **contract.SEALED_ENVIRONMENT,
        **dict.fromkeys(contract.REQUIRED_SHA256_ENVIRONMENT, "a" * 64),
        "WM4VLA_SEED": "0",
        "PYTHONHASHSEED": "0",
        "WM4VLA_TRAINING_CODE_GIT_COMMIT": "b" * 40,
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "WM4VLA_ACTOR_PLACEMENT": "0-7",
    }


def test_eight_gpu_launch_accepts_only_the_sealed_shape():
    contract.validate_launch(["+runner.resume_dir=null"], _environment())


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("WM4VLA_OPTIMIZER_STEPS", "30000", "WM4VLA_OPTIMIZER_STEPS"),
        ("WM4VLA_GLOBAL_BATCH", "32", "WM4VLA_GLOBAL_BATCH"),
        ("CUDA_VISIBLE_DEVICES", "0,1,2,3", "CUDA_VISIBLE_DEVICES"),
        ("WM4VLA_ACTOR_PLACEMENT", "0-3", "WM4VLA_ACTOR_PLACEMENT"),
    ],
)
def test_eight_gpu_launch_rejects_contract_drift(name, value, message):
    environment = _environment()
    environment[name] = value

    with pytest.raises(contract.LaunchContractError, match=message):
        contract.validate_launch(["+runner.resume_dir=null"], environment)


def test_eight_gpu_launch_rejects_scientific_hydra_override():
    with pytest.raises(contract.LaunchContractError, match="permits only"):
        contract.validate_launch(
            ["+runner.resume_dir=null", "actor.optim.lr=0.001"],
            _environment(),
        )
