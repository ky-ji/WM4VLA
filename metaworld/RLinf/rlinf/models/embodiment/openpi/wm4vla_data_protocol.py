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

"""OpenPI data-order controls used by canonical WM4VLA SFT."""

from __future__ import annotations

import logging
from typing import Any


def find_data_sampler(data_loader: Any) -> Any | None:
    """Find a sampler through RLinf/OpenPI's nested loader wrappers."""

    pending = [data_loader]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        if candidate is None or id(candidate) in visited:
            continue
        visited.add(id(candidate))

        sampler = getattr(candidate, "sampler", None)
        if sampler is not None:
            return sampler
        for attribute in ("_data_loader", "torch_loader"):
            nested = getattr(candidate, attribute, None)
            if nested is not None:
                pending.append(nested)
    return None


def openpi_torch_loader(data_loader: Any) -> tuple[Any | None, Any | None]:
    """Return OpenPI's TorchDataLoader wrapper and inner torch DataLoader."""

    wrapper = getattr(data_loader, "_data_loader", None)
    if wrapper is None:
        return None, None
    torch_loader = getattr(wrapper, "torch_loader", None)
    if torch_loader is None:
        torch_loader = getattr(wrapper, "_data_loader", None)
    return wrapper, torch_loader


def configure_openpi_data_protocol(
    data_loader: Any,
    *,
    openpi_global_batch_size: int,
    actor_global_batch_size: int,
    actor_micro_batch_size: int,
    seed: int,
    strict: bool,
) -> None:
    """Seed OpenPI shuffling and turn its infinite loader into finite epochs."""

    wrapper, torch_loader = openpi_torch_loader(data_loader)
    if wrapper is None or torch_loader is None:
        message = (
            "Unsupported OpenPI loader internals: cannot enforce sampler "
            "epoch or exact data resume."
        )
        if strict:
            raise RuntimeError(message)
        logging.warning(message)
        return

    sampler = find_data_sampler(data_loader)
    if sampler is None or not hasattr(sampler, "set_epoch"):
        message = "OpenPI distributed sampler does not expose set_epoch()."
        if strict:
            raise RuntimeError(message)
        logging.warning(message)
        return

    expected_seed = int(seed)
    if not hasattr(sampler, "seed"):
        if strict:
            raise RuntimeError("OpenPI sampler does not expose a seed field.")
    else:
        sampler.seed = expected_seed
    sampler.set_epoch(0)

    local_batch_size = int(getattr(torch_loader, "batch_size", -1))
    expected_local_batch = int(actor_micro_batch_size)
    if local_batch_size != expected_local_batch:
        raise RuntimeError(
            "OpenPI local batch does not match actor.micro_batch_size: "
            f"{local_batch_size} != {expected_local_batch}."
        )
    if int(openpi_global_batch_size) != int(actor_global_batch_size):
        raise RuntimeError(
            "OpenPI global batch does not match actor.global_batch_size: "
            f"{openpi_global_batch_size} != {actor_global_batch_size}."
        )
    if strict and int(getattr(torch_loader, "num_workers", -1)) != 0:
        raise RuntimeError(
            "Exact OpenPI resume requires num_workers=0; worker-prefetch "
            "position is otherwise not checkpointed."
        )

    # RLinf/openpi's loader is infinite by default and therefore repeats
    # DistributedSampler epoch 0 forever. Bound it to one underlying torch
    # epoch so FSDPSftWorker can advance sampler.set_epoch(epoch).
    if not hasattr(wrapper, "_num_batches"):
        if strict:
            raise RuntimeError(
                "OpenPI loader cannot be epoch-bounded for exact shuffling."
            )
    else:
        wrapper._num_batches = len(torch_loader)
    logging.info(
        "Configured OpenPI data protocol: global_batch=%s, local_batch=%s, "
        "epoch_batches=%s, seed=%s, num_workers=%s",
        openpi_global_batch_size,
        local_batch_size,
        len(torch_loader),
        expected_seed,
        getattr(torch_loader, "num_workers", None),
    )
