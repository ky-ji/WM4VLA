from __future__ import annotations

import math

from wm4vla.distributed.exact_global_batch import (
    ExactGlobalBatchDistributedSampler,
    build_exact_global_batch_dataloader,
    global_mean_loss_scale,
    rank_batch_size,
    rank_batch_sizes,
)


def test_128_examples_partition_exactly_across_21_ranks() -> None:
    sizes = rank_batch_sizes(128, 21)
    assert sizes == (7, 7) + (6,) * 19
    assert sum(sizes) == 128


def test_128_examples_partition_exactly_across_18_ranks() -> None:
    sizes = rank_batch_sizes(128, 18)
    assert sizes == (8, 8) + (7,) * 16
    assert sum(sizes) == 128


def test_18_rank_samplers_have_equal_steps_and_no_overlap() -> None:
    dataset = range(128 * 2 + 31)
    samplers = [
        ExactGlobalBatchDistributedSampler(
            dataset,
            128,
            num_replicas=18,
            rank=rank,
            shuffle=False,
        )
        for rank in range(18)
    ]
    assert {len(sampler) // sampler.local_batch_size for sampler in samplers} == {2}

    rank_indices = [list(sampler) for sampler in samplers]
    for batch_index in range(2):
        batch = []
        for sampler, indices in zip(samplers, rank_indices, strict=True):
            start = batch_index * sampler.local_batch_size
            batch.extend(indices[start : start + sampler.local_batch_size])
        assert sorted(batch) == list(range(batch_index * 128, (batch_index + 1) * 128))


def test_each_sampler_has_equal_microbatch_count_and_no_overlap() -> None:
    dataset = range(128 * 3 + 17)
    samplers = [
        ExactGlobalBatchDistributedSampler(
            dataset,
            128,
            num_replicas=21,
            rank=rank,
            shuffle=False,
        )
        for rank in range(21)
    ]
    assert {len(sampler) // sampler.local_batch_size for sampler in samplers} == {3}

    rank_indices = [list(sampler) for sampler in samplers]
    for batch_index in range(3):
        batch = []
        for sampler, indices in zip(samplers, rank_indices, strict=True):
            start = batch_index * sampler.local_batch_size
            batch.extend(indices[start : start + sampler.local_batch_size])
        assert sorted(batch) == list(range(batch_index * 128, (batch_index + 1) * 128))


def test_shuffle_is_deterministic_and_epoch_sensitive() -> None:
    sampler = ExactGlobalBatchDistributedSampler(
        range(512),
        128,
        num_replicas=21,
        rank=3,
        shuffle=True,
        seed=9,
    )
    epoch0 = list(sampler)
    assert list(sampler) == epoch0
    sampler.set_epoch(1)
    assert list(sampler) != epoch0


def test_rank_weighting_recovers_global_example_mean() -> None:
    sizes = rank_batch_sizes(128, 21)
    local_means = [float(rank + 1) for rank in range(21)]
    reduced_rank_mean = sum(
        mean * global_mean_loss_scale(size, 128, 21)
        for mean, size in zip(local_means, sizes, strict=True)
    ) / 21
    direct_example_mean = sum(mean * size for mean, size in zip(local_means, sizes, strict=True)) / 128
    assert math.isclose(reduced_rank_mean, direct_example_mean, rel_tol=0, abs_tol=1e-12)
    assert rank_batch_size(128, 21, 0) == 7
    assert rank_batch_size(128, 21, 20) == 6


def test_18_rank_weighting_recovers_global_example_mean() -> None:
    sizes = rank_batch_sizes(128, 18)
    local_means = [float(rank + 1) for rank in range(18)]
    reduced_rank_mean = sum(
        mean * global_mean_loss_scale(size, 128, 18)
        for mean, size in zip(local_means, sizes, strict=True)
    ) / 18
    direct_example_mean = sum(mean * size for mean, size in zip(local_means, sizes, strict=True)) / 128

    assert math.isclose(reduced_rank_mean, direct_example_mean, rel_tol=0, abs_tol=1e-12)
    assert global_mean_loss_scale(8, 128, 18) == 1.125
    assert global_mean_loss_scale(7, 128, 18) == 0.984375


def test_builder_ignores_inherited_cosmos_joint_dataloader_config() -> None:
    loader = build_exact_global_batch_dataloader(
        range(8),
        4,
        expected_world_size=1,
        shuffle=False,
        dataloaders={"stale_joint_loader": {"ratio": 1}},
    )

    assert loader.batch_size == 4
    assert next(iter(loader)).tolist() == [0, 1, 2, 3]


def test_builder_configures_worker_prefetch() -> None:
    loader = build_exact_global_batch_dataloader(
        range(8),
        4,
        expected_world_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    assert loader.num_workers == 1
    assert loader.pin_memory is True
    assert loader.persistent_workers is True
    assert loader.prefetch_factor == 2
