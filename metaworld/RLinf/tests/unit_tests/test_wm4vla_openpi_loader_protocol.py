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


import torch

from rlinf.models.embodiment.openpi.wm4vla_data_protocol import (
    configure_openpi_data_protocol,
    openpi_torch_loader,
)


class _Sampler:
    def __init__(self):
        self.seed = 0
        self.epoch = None

    def set_epoch(self, epoch):
        self.epoch = epoch


class _TorchLoader:
    def __init__(self):
        self.batch_size = 8
        self.num_workers = 0
        self.sampler = _Sampler()
        self.generator = torch.Generator().manual_seed(0)

    def __len__(self):
        return 17


class _OpenPIWrapper:
    def __init__(self):
        self._num_batches = None
        self.torch_loader = _TorchLoader()


class _OpenPIDataLoader:
    def __init__(self):
        self._data_loader = _OpenPIWrapper()


def test_openpi_loader_has_seeded_finite_sampler_epochs():
    data_loader = _OpenPIDataLoader()

    configure_openpi_data_protocol(
        data_loader,
        openpi_global_batch_size=32,
        actor_global_batch_size=32,
        actor_micro_batch_size=8,
        seed=42,
        strict=True,
    )

    wrapper, torch_loader = openpi_torch_loader(data_loader)
    assert wrapper._num_batches == 17
    assert torch_loader.sampler.seed == 42
    assert torch_loader.sampler.epoch == 0
