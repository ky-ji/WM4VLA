"""wm4vla dataloader registrations for Hydra ConfigStore.

Extracted from cosmos_predict2/_src/predict2/action/configs/action_conditioned/data.py.
Registers LIBERO LeRobot, PI LIBERO, and MetaWorld dataloaders.
"""

import os
from pathlib import Path

import torch
from hydra.core.config_store import ConfigStore
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from wm4vla.configs.wm_conditioning import (
    DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
    DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
    METAWORLD_TRAIN_DELAY_MAX,
    METAWORLD_TRAIN_DELAY_MIN,
    TRAIN_DELAY_MAX,
)
from wm4vla.datasets.dataset_lerobot_libero import LeRobotLiberoDataset
from wm4vla.datasets.dataset_metaworld import MetaWorldDataset
from wm4vla.datasets.dataset_pi_libero import PILiberoDataset
from wm4vla.distributed.exact_global_batch import build_exact_global_batch_dataloader


def _get_sampler(dataset, seed: int = 0, shuffle: bool = True):
    return DistributedSampler(
        dataset,
        num_replicas=parallel_state.get_data_parallel_world_size(),
        rank=parallel_state.get_data_parallel_rank(),
        shuffle=bool(shuffle),
        seed=int(seed),
    )


def _collate_paired_view_batch(batch, *, shared_text_embeddings: bool = False):
    """Flatten dataset-produced view samples into one training batch.

    Each dataset item already contains one or more view samples with shape:
      video: [V, 3, 5, H, W]
      action: [V, max_delay, slot_dim]
      delay_scalar: [V, 1]
      ...

    When DataLoader batch_size = N, `batch` is a list of N such dicts.
    This collate function concatenates along the leading view dimension
    so the trainer receives standard tensors:
      video: [sum(V), 3, 5, H, W]
      action: [sum(V), max_delay, slot_dim]
      delay_scalar: [sum(V), 1]
    """
    assert len(batch) > 0, "Empty batch is not allowed"

    collated = {}
    tensor_cat_keys = {
        "video",
        "action",
        "delay_scalar",
        "fps",
        "image_size",
        "padding_mask",
        "t5_text_embeddings",
    }

    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if key == "__key__":
            flat_keys = []
            for value in values:
                if isinstance(value, list):
                    flat_keys.extend(value)
                else:
                    flat_keys.append(value)
            collated[key] = flat_keys
        elif key == "t5_text_embeddings" and shared_text_embeddings:
            ref = values[0]
            for item_index, value in enumerate(values[1:], start=1):
                if (
                    value.shape != ref.shape
                    or value.dtype != ref.dtype
                    or value.device != ref.device
                    or value.data_ptr() != ref.data_ptr()
                    or value.stride() != ref.stride()
                    or value.storage_offset() != ref.storage_offset()
                ):
                    raise ValueError(
                        "shared DreamDojo CR1 embedding differs at "
                        f"batch item {item_index}"
                    )
            collated[key] = ref
        elif key in tensor_cat_keys:
            collated[key] = torch.cat(values, dim=0)
        elif key == "num_frames":
            collated[key] = values[0]
        else:
            collated[key] = values

    return collated


def _collate_dreamdojo_cr1_batch(batch):
    """Keep the shared 98 MiB CR1 tensor singleton until GPU projection."""
    return _collate_paired_view_batch(batch, shared_text_embeddings=True)


def register_wm4vla_data():
    """Register all wm4vla dataloaders into Hydra ConfigStore."""
    cs = ConfigStore.instance()

    # ── LIBERO LeRobot paired-view short-video (256×256, state_t=2) ─────────
    _lerobot_libero_data_root = os.environ.get(
        "LEROBOT_LIBERO_DATA_ROOT",
        "../cosmos-predict2.5/lerobot/lerobot--libero_spatial_image@v2.0",
    )
    _t5_emb_path = os.environ.get("LEROBOT_LIBERO_T5_EMB_PATH", None)

    def _lerobot_pair(task_indices=None):
        """Create a (train, val) dataset pair for LeRobot LIBERO."""
        train_ds = L(LeRobotLiberoDataset)(
            data_root=_lerobot_libero_data_root,
            max_delay=TRAIN_DELAY_MAX,
            val_ratio=0.1,
            mode="train",
            seed=0,
            t5_emb_path=_t5_emb_path,
            task_indices=task_indices,
        )
        val_ds = L(LeRobotLiberoDataset)(
            data_root=_lerobot_libero_data_root,
            max_delay=TRAIN_DELAY_MAX,
            val_ratio=0.1,
            mode="val",
            seed=0,
            t5_emb_path=_t5_emb_path,
            task_indices=task_indices,
        )
        train_dl = L(DataLoader)(
            dataset=train_ds,
            sampler=L(_get_sampler)(dataset=train_ds),
            batch_size=1,
            drop_last=True,
            collate_fn=_collate_paired_view_batch,
        )
        val_dl = L(DataLoader)(
            dataset=val_ds,
            sampler=L(_get_sampler)(dataset=val_ds),
            batch_size=1,
            drop_last=True,
            collate_fn=_collate_paired_view_batch,
        )
        return train_dl, val_dl

    # Full dataset (all tasks)
    train_dl, val_dl = _lerobot_pair()
    cs.store(group="data_train", package="dataloader_train", name="lerobot_libero_dual_cam_256_train", node=train_dl)
    cs.store(group="data_val", package="dataloader_val", name="lerobot_libero_dual_cam_256_val", node=val_dl)

    # Task 0 only
    train_dl, val_dl = _lerobot_pair(task_indices=[0])
    cs.store(
        group="data_train", package="dataloader_train", name="lerobot_libero_dual_cam_256_task0_train", node=train_dl
    )
    cs.store(group="data_val", package="dataloader_val", name="lerobot_libero_dual_cam_256_task0_val", node=val_dl)

    # Task 0 + 1
    train_dl, val_dl = _lerobot_pair(task_indices=[0, 1])
    cs.store(
        group="data_train", package="dataloader_train", name="lerobot_libero_dual_cam_256_task01_train", node=train_dl
    )
    cs.store(group="data_val", package="dataloader_val", name="lerobot_libero_dual_cam_256_task01_val", node=val_dl)

    # ── physical-intelligence/libero paired-view short-video (256x256) ──────
    _pi_libero_data_root = os.environ.get(
        "PI_LIBERO_DATA_ROOT",
        "./data/physical-intelligence/libero",
    )
    _pi_t5_emb_path = os.environ.get("PI_LIBERO_T5_EMB_PATH", None)

    def _pi_libero_pair(benchmark=None):
        """Create a (train, val) dataset pair for physical-intelligence/libero."""
        train_ds = L(PILiberoDataset)(
            data_root=_pi_libero_data_root,
            max_delay=TRAIN_DELAY_MAX,
            val_ratio=0.1,
            mode="train",
            seed=0,
            t5_emb_path=_pi_t5_emb_path,
            benchmark=benchmark,
        )
        val_ds = L(PILiberoDataset)(
            data_root=_pi_libero_data_root,
            max_delay=TRAIN_DELAY_MAX,
            val_ratio=0.1,
            mode="val",
            seed=0,
            t5_emb_path=_pi_t5_emb_path,
            benchmark=benchmark,
        )
        train_dl = L(DataLoader)(
            dataset=train_ds,
            sampler=L(_get_sampler)(dataset=train_ds),
            batch_size=1,
            drop_last=True,
            collate_fn=_collate_paired_view_batch,
        )
        val_dl = L(DataLoader)(
            dataset=val_ds,
            sampler=L(_get_sampler)(dataset=val_ds),
            batch_size=1,
            drop_last=True,
            collate_fn=_collate_paired_view_batch,
        )
        return train_dl, val_dl

    for benchmark_name, store_prefix in [
        (None, "pi_libero_all_256"),
        ("libero_10", "pi_libero_10_256"),
        ("libero_goal", "pi_libero_goal_256"),
        ("libero_object", "pi_libero_object_256"),
        ("libero_spatial", "pi_libero_spatial_256"),
    ]:
        train_dl, val_dl = _pi_libero_pair(benchmark=benchmark_name)
        cs.store(
            group="data_train",
            package="dataloader_train",
            name=f"{store_prefix}_train",
            node=train_dl,
        )
        cs.store(
            group="data_val",
            package="dataloader_val",
            name=f"{store_prefix}_val",
            node=val_dl,
        )

    # -- MetaWorld MT50 single-view short-video (source images -> 256x256) ---
    _metaworld_data_root = os.environ.get(
        "METAWORLD_DATA_ROOT",
        str(Path(__file__).resolve().parents[3] / "data" / "lerobot" / "metaworld_mt50"),
    )
    _metaworld_t5_emb_path = os.environ.get("METAWORLD_T5_EMB_PATH", None)
    _dreamdojo_cr1_emb_path = os.environ.get("DREAMDOJO_CR1_EMB_PATH", None)
    # The paper split is immutable across replicates.  Only the distributed
    # sampler follows the replicate/stage seed.
    _metaworld_split_seed = int(os.environ.get("WM4VLA_METAWORLD_SPLIT_SEED", "0"))
    _metaworld_sampler_seed = int(os.environ.get("WM4VLA_METAWORLD_SAMPLER_SEED", "0"))
    _metaworld_external_validation_manifest = os.environ.get("METAWORLD_EXTERNAL_VALIDATION_MANIFEST")
    _metaworld_external_validation_file_sha256 = os.environ.get("METAWORLD_EXTERNAL_VALIDATION_FILE_SHA256")
    _metaworld_external_validation_identity_sha256 = os.environ.get("METAWORLD_EXTERNAL_VALIDATION_IDENTITY_SHA256")
    _metaworld_external_validation_dataset_entries_sha256 = os.environ.get(
        "METAWORLD_EXTERNAL_VALIDATION_DATASET_ENTRIES_SHA256"
    )
    _metaworld_external_validation_dataset_tree_sha256 = os.environ.get(
        "METAWORLD_EXTERNAL_VALIDATION_DATASET_TREE_SHA256"
    )

    def _metaworld_pair(
        task_indices=None,
        *,
        joint_delay_tree: bool = False,
        action_encoding: str = "wm4vla_masked_v1",
        text_encoding: str = "t5_task_v1",
        max_delay: int = METAWORLD_TRAIN_DELAY_MAX,
        supported_delay_min: int = METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_min: int | None = None,
        sampled_delay_max: int | None = None,
        exact_global_batch_size: int | None = None,
        expected_world_size: int | None = None,
        shared_delay_k6_exact: bool = False,
    ):
        """Create a (train, val) dataset pair for MetaWorld MT50."""
        collate_fn = (
            _collate_dreamdojo_cr1_batch
            if text_encoding == "dreamdojo_cr1_empty_v1"
            else _collate_paired_view_batch
        )
        train_ds = L(MetaWorldDataset)(
            data_root=_metaworld_data_root,
            max_delay=max_delay,
            supported_delay_min=supported_delay_min,
            sampled_delay_min=sampled_delay_min,
            sampled_delay_max=sampled_delay_max,
            val_ratio=0.1,
            mode="train",
            seed=_metaworld_split_seed,
            t5_emb_path=_metaworld_t5_emb_path,
            task_indices=task_indices,
            joint_delay_tree=joint_delay_tree,
            external_validation_manifest=_metaworld_external_validation_manifest,
            external_validation_file_sha256=_metaworld_external_validation_file_sha256,
            external_validation_identity_sha256=_metaworld_external_validation_identity_sha256,
            external_validation_dataset_entries_sha256=(_metaworld_external_validation_dataset_entries_sha256),
            external_validation_dataset_tree_sha256=(_metaworld_external_validation_dataset_tree_sha256),
            action_encoding=action_encoding,
            text_encoding=text_encoding,
            dreamdojo_cr1_emb_path=_dreamdojo_cr1_emb_path,
            shared_delay_k6_exact=shared_delay_k6_exact,
        )
        val_ds = L(MetaWorldDataset)(
            data_root=_metaworld_data_root,
            max_delay=max_delay,
            supported_delay_min=supported_delay_min,
            sampled_delay_min=sampled_delay_min,
            sampled_delay_max=sampled_delay_max,
            val_ratio=0.1,
            mode="val",
            seed=_metaworld_split_seed,
            t5_emb_path=_metaworld_t5_emb_path,
            task_indices=task_indices,
            joint_delay_tree=joint_delay_tree,
            external_validation_manifest=_metaworld_external_validation_manifest,
            external_validation_file_sha256=_metaworld_external_validation_file_sha256,
            external_validation_identity_sha256=_metaworld_external_validation_identity_sha256,
            external_validation_dataset_entries_sha256=(_metaworld_external_validation_dataset_entries_sha256),
            external_validation_dataset_tree_sha256=(_metaworld_external_validation_dataset_tree_sha256),
            action_encoding=action_encoding,
            text_encoding=text_encoding,
            dreamdojo_cr1_emb_path=_dreamdojo_cr1_emb_path,
            shared_delay_k6_exact=shared_delay_k6_exact,
        )
        if exact_global_batch_size is None:
            train_dl = L(DataLoader)(
                dataset=train_ds,
                sampler=L(_get_sampler)(dataset=train_ds, seed=_metaworld_sampler_seed),
                batch_size=1,
                drop_last=True,
                collate_fn=collate_fn,
            )
        else:
            train_dl = L(build_exact_global_batch_dataloader)(
                dataset=train_ds,
                global_batch_size=exact_global_batch_size,
                expected_world_size=expected_world_size,
                shuffle=True,
                seed=_metaworld_sampler_seed,
                collate_fn=collate_fn,
                num_workers=0,
            )
        val_dl = L(DataLoader)(
            dataset=val_ds,
            sampler=L(_get_sampler)(dataset=val_ds, seed=_metaworld_sampler_seed, shuffle=False),
            batch_size=1,
            drop_last=True,
            collate_fn=collate_fn,
        )
        return train_dl, val_dl

    train_dl, val_dl = _metaworld_pair()
    cs.store(group="data_train", package="dataloader_train", name="metaworld_mt50_256_train", node=train_dl)
    cs.store(group="data_val", package="dataloader_val", name="metaworld_mt50_256_val", node=val_dl)

    train_dl, val_dl = _metaworld_pair(task_indices=[0])
    cs.store(group="data_train", package="dataloader_train", name="metaworld_mt50_256_task0_train", node=train_dl)
    cs.store(group="data_val", package="dataloader_val", name="metaworld_mt50_256_task0_val", node=val_dl)

    # Joint-delay Tree ablation: one environment anchor contains six exact K1
    # clips.  The model batch-encodes the clips and packs [O,F1,...,F6].
    train_dl, val_dl = _metaworld_pair(joint_delay_tree=True)
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="metaworld_mt50_256_k6_tree_train",
        node=train_dl,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="metaworld_mt50_256_k6_tree_val",
        node=val_dl,
    )

    # DMD2 needs an ordinary per-rank DataLoader because its local batch size
    # is controlled by the distillation launcher.  The exact-global-batch
    # loader below is reserved for the original uneven-rank teacher run.
    train_dl, val_dl = _metaworld_pair(
        action_encoding="dreamdojo_union_reserved_v1",
        text_encoding="dreamdojo_cr1_empty_v1",
        max_delay=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        supported_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_max=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
    )
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="metaworld_mt50_256_dreamdojo_distill_train",
        node=train_dl,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="metaworld_mt50_256_dreamdojo_distill_val",
        node=val_dl,
    )

    # DreamDojo uses its official 384-D union-action layout.  The launcher can
    # override the registered 21-rank default while retaining global batch 128.
    train_dl, val_dl = _metaworld_pair(
        action_encoding="dreamdojo_union_reserved_v1",
        text_encoding="dreamdojo_cr1_empty_v1",
        max_delay=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        supported_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_max=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        exact_global_batch_size=128,
        expected_world_size=21,
    )
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="metaworld_mt50_256_dreamdojo_exact128_train",
        node=train_dl,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="metaworld_mt50_256_dreamdojo_val",
        node=val_dl,
    )

    train_dl, val_dl = _metaworld_pair(
        action_encoding="dreamdojo_union_reserved_v1",
        text_encoding="dreamdojo_cr1_empty_v1",
        max_delay=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        supported_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_min=DREAMDOJO_METAWORLD_TRAIN_DELAY_MIN,
        sampled_delay_max=DREAMDOJO_METAWORLD_TRAIN_DELAY_MAX,
        exact_global_batch_size=7,
        expected_world_size=7,
        shared_delay_k6_exact=True,
    )
    cs.store(
        group="data_train",
        package="dataloader_train",
        name="metaworld_mt50_256_dreamdojo_k6_exact7_train",
        node=train_dl,
    )
    cs.store(
        group="data_val",
        package="dataloader_val",
        name="metaworld_mt50_256_dreamdojo_k6_val",
        node=val_dl,
    )
