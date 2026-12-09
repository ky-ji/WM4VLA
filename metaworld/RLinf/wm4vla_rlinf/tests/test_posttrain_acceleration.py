# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import pytest
import torch
from wm4vla_rlinf.adapters.posttrain_acceleration import (
    PostTrainAccelerationConfig,
    PostTrainAccelerationRuntime,
    _install_t5_prefix_kv_cache,
    _validate_fastpath_difference,
)


def test_posttrain_config_rejects_unknown_option():
    with pytest.raises(
        ValueError,
        match="Unknown posttrain_acceleration option.*compiel_net",
    ):
        PostTrainAccelerationConfig.from_mapping({"compiel_net": "reduce-overhead"})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"enabled": True, "compile_net": "none"},
            "compile_fullgraph requires compile_net",
        ),
        (
            {
                "enabled": True,
                "compile_net": "none",
                "compile_fullgraph": False,
                "compile_compatible_rope": False,
            },
            "precompute_rope_cos_sin requires compile_compatible_rope",
        ),
        (
            {"enabled": True, "precompute_t5_prefix_kv": True},
            "precompute_t5_prefix_kv requires a non-empty fixed_t5_prompt",
        ),
    ],
)
def test_posttrain_config_rejects_invalid_dependencies(options, message):
    with pytest.raises(ValueError, match=message):
        PostTrainAccelerationConfig.from_mapping(options)


def test_posttrain_config_builds_model_construction_overrides():
    assert PostTrainAccelerationConfig.from_mapping(None).experiment_opts() == []

    enabled = PostTrainAccelerationConfig.from_mapping({"enabled": True})
    assert enabled.experiment_opts() == [
        "++model.config.inference_student_only=true",
        "++model.config.load_teacher_weights=false",
        "++model.config.fsdp_shard_size=1",
        "++model.config.net.sac_config.mode=none",
    ]

    no_sac_override = PostTrainAccelerationConfig.from_mapping(
        {"enabled": True, "disable_sac": False}
    )
    assert no_sac_override.experiment_opts() == [
        "++model.config.inference_student_only=true",
        "++model.config.load_teacher_weights=false",
        "++model.config.fsdp_shard_size=1",
    ]


def test_fixed_prompt_runtime_rejects_prompt_change_before_reuse():
    config = PostTrainAccelerationConfig.from_mapping(
        {
            "enabled": True,
            "compile_net": "none",
            "compile_fullgraph": False,
            "precompute_rope_cos_sin": False,
            "precompute_t5_prefix_kv": True,
            "fixed_t5_prompt": "push the puck",
        }
    )
    projected = torch.ones((1, 512, 8), dtype=torch.bfloat16)
    runtime = PostTrainAccelerationRuntime(
        config=config,
        stats={"enabled": True},
        fixed_t5_prompt="push the puck",
        fixed_projected_t5=projected,
    )

    accepted = runtime.prepare_t5_embeddings(
        "push the puck",
        torch.zeros_like(projected),
    )
    assert accepted is projected

    with pytest.raises(
        ValueError,
        match="fixed to prompt.*push the puck.*received.*open the door",
    ):
        runtime.prepare_t5_embeddings(
            "open the door",
            torch.zeros_like(projected),
        )


def test_fastpath_difference_validation_fails_closed():
    max_abs_diff, mean_abs_diff = _validate_fastpath_difference(
        "test",
        torch.tensor([0.0, 0.5]),
        allowed_max_abs_diff=0.5,
    )
    assert max_abs_diff == 0.5
    assert mean_abs_diff == 0.25

    with pytest.raises(RuntimeError, match="non-finite"):
        _validate_fastpath_difference(
            "test",
            torch.tensor([torch.nan]),
            allowed_max_abs_diff=1.0,
        )
    with pytest.raises(RuntimeError, match="canary failed"):
        _validate_fastpath_difference(
            "test",
            torch.tensor([0.51]),
            allowed_max_abs_diff=0.5,
        )


def test_t5_prefix_kv_cache_rejects_bad_shape_and_non_finite_values():
    with pytest.raises(ValueError, match="expects shape"):
        _install_t5_prefix_kv_cache(
            torch.nn.Identity(),
            torch.zeros((1, 511, 1024)),
        )

    non_finite = torch.zeros((1, 512, 1024))
    non_finite[0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="requires finite"):
        _install_t5_prefix_kv_cache(torch.nn.Identity(), non_finite)
