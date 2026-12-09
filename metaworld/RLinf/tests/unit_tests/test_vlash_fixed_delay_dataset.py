# Copyright 2026 The RLinf Authors.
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

import pytest

from rlinf.models.embodiment.vlash.datasets import VLASHDataset


def _dataset(*, max_delay_steps: int, fixed_delay_steps: int | None):
    dataset = VLASHDataset.__new__(VLASHDataset)
    dataset.max_delay_steps = max_delay_steps
    dataset.fixed_delay_steps = fixed_delay_steps
    return dataset


def test_fixed_delay_overrides_random_delay_range():
    dataset = _dataset(max_delay_steps=8, fixed_delay_steps=1)

    assert {dataset._sample_delay_steps() for _ in range(20)} == {1}


def test_zero_max_delay_returns_zero():
    dataset = _dataset(max_delay_steps=0, fixed_delay_steps=None)

    assert dataset._sample_delay_steps() == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_delay_steps": -1}, "max_delay_steps must be non-negative"),
        ({"fixed_delay_steps": -1}, "fixed_delay_steps must be non-negative"),
    ],
)
def test_negative_delay_is_rejected_before_dataset_loading(kwargs, message):
    with pytest.raises(ValueError, match=message):
        VLASHDataset("unused/repo", **kwargs)
