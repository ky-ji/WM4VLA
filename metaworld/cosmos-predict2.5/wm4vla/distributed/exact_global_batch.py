"""Exact global batches when the batch is not divisible by data-parallel size.

The DreamDojo run retains the reference global batch of 128 even when it is
not divisible by the data-parallel world size.  Every rank still yields the
same number of microbatches, so collective training cannot deadlock at an
epoch boundary.
"""

from __future__ import annotations

from collections.abc import Iterator, Sized
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader, Sampler


def rank_batch_sizes(global_batch_size: int, world_size: int) -> tuple[int, ...]:
    """Return the deterministic low-rank-first partition of a global batch."""

    if global_batch_size <= 0:
        raise ValueError("global_batch_size must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if global_batch_size < world_size:
        raise ValueError(
            f"global_batch_size={global_batch_size} must be at least world_size={world_size}"
        )
    quotient, remainder = divmod(global_batch_size, world_size)
    return tuple(quotient + (rank < remainder) for rank in range(world_size))


def rank_batch_size(global_batch_size: int, world_size: int, rank: int) -> int:
    """Return one rank's local batch size for the exact partition."""

    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} must be in [0, {world_size})")
    return rank_batch_sizes(global_batch_size, world_size)[rank]


def global_mean_loss_scale(local_batch_size: int, global_batch_size: int, world_size: int) -> float:
    """Scale a local mean before the data-parallel mean reduction.

    FSDP/DDP averages rank gradients.  Multiplying each local mean by
    ``local_batch_size * world_size / global_batch_size`` makes that averaged
    gradient exactly equal to a mean over all examples in the global batch.
    """

    if local_batch_size <= 0:
        raise ValueError("local_batch_size must be positive")
    sizes = rank_batch_sizes(global_batch_size, world_size)
    if local_batch_size not in set(sizes):
        raise ValueError(
            f"local_batch_size={local_batch_size} is not in the exact partition {sizes}"
        )
    return local_batch_size * world_size / global_batch_size


def _data_parallel_rank_world() -> tuple[int, int]:
    """Resolve the data-parallel rank after Cosmos initializes Megatron."""

    try:
        from megatron.core import parallel_state

        if parallel_state.is_initialized():
            return (
                int(parallel_state.get_data_parallel_rank()),
                int(parallel_state.get_data_parallel_world_size()),
            )
    except (ImportError, RuntimeError):
        pass

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


class ExactGlobalBatchDistributedSampler(Sampler[int]):
    """Partition each shuffled global batch across ranks without padding."""

    def __init__(
        self,
        dataset: Sized,
        global_batch_size: int,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.global_batch_size = int(global_batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        self.local_batch_sizes = rank_batch_sizes(self.global_batch_size, self.num_replicas)
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(f"rank={self.rank} must be in [0, {self.num_replicas})")
        self.local_batch_size = self.local_batch_sizes[self.rank]
        self._rank_start = sum(self.local_batch_sizes[: self.rank])
        self._num_global_batches = len(self.dataset) // self.global_batch_size
        if self._num_global_batches == 0:
            raise ValueError(
                f"dataset length {len(self.dataset)} is smaller than global batch {self.global_batch_size}"
            )

    def __iter__(self) -> Iterator[int]:
        dataset_size = len(self.dataset)
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(dataset_size, generator=generator).tolist()
        else:
            indices = list(range(dataset_size))

        usable = self._num_global_batches * self.global_batch_size
        for global_start in range(0, usable, self.global_batch_size):
            local_start = global_start + self._rank_start
            local_end = local_start + self.local_batch_size
            yield from indices[local_start:local_end]

    def __len__(self) -> int:
        return self._num_global_batches * self.local_batch_size

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)


def build_exact_global_batch_dataloader(
    dataset: Sized,
    global_batch_size: int,
    *,
    dataloaders: Any | None = None,
    expected_world_size: int | None = None,
    shuffle: bool = True,
    seed: int = 0,
    collate_fn: Callable[[list[Any]], Any] | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> DataLoader:
    """Build a finite DataLoader whose steps contain an exact global batch.

    ``dataloaders`` is an intentionally ignored compatibility argument.  The
    upstream Cosmos checkpoint experiment leaves its joint-loader subtree in
    ``dataloader_train`` when a concrete data config is merged by Hydra.  Most
    Cosmos launch commands delete that stale subtree explicitly; accepting it
    here also keeps direct programmatic composition safe.
    """

    del dataloaders

    rank, world_size = _data_parallel_rank_world()
    if expected_world_size is not None and world_size != int(expected_world_size):
        raise RuntimeError(
            f"exact global batch expects data-parallel world_size={expected_world_size}, got {world_size}"
        )
    sampler = ExactGlobalBatchDistributedSampler(
        dataset,
        global_batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=sampler.local_batch_size,
        drop_last=True,
        collate_fn=collate_fn,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
        prefetch_factor=(
            int(prefetch_factor)
            if int(num_workers) > 0 and prefetch_factor is not None
            else None
        ),
    )
