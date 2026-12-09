"""Generate per-delay offline policy datasets from an env-only world model.

Example:
CUDA_VISIBLE_DEVICES=0 uv run src/generate_wm_delay_datasets.py \
  --config.run-path ./expert \
  --config.wm-checkpoint-path ./outputs/train/action_sequence_temporal_mlp/checkpoints/best.pkl \
  --config.output-dir ./wm_policy_data/env_delay_datasets \
  --config.min-delay 1 \
  --config.max-delay 12 \
  --config.max-samples-per-level 200000
"""

import dataclasses
import json
import pathlib
import pickle
from typing import Any, Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import tqdm_loggable.auto as tqdm
import tyro

import compute_robot_indices
import mlp_action_sequence_env_progressive_curriculum as wm_runtime
import model as _model


DEFAULT_LEVEL_PATHS = (
    "worlds/l/grasp_easy.json",
    "worlds/l/catapult.json",
    "worlds/l/cartpole_thrust.json",
    "worlds/l/hard_lunar_lander.json",
    "worlds/l/mjc_half_cheetah.json",
    "worlds/l/mjc_swimmer.json",
    "worlds/l/mjc_walker.json",
    "worlds/l/h17_unicycle.json",
    "worlds/l/chain_lander.json",
    "worlds/l/catcher_v3.json",
    "worlds/l/trampoline.json",
    "worlds/l/car_launch.json",
)


@dataclasses.dataclass(frozen=True)
class Config:
    # Original expert data root. Must contain data/<level_name>.npz.
    run_path: str
    wm_checkpoint_path: str
    output_dir: str = "wm_policy_data/env_delay_datasets"
    level_paths: Sequence[str] = DEFAULT_LEVEL_PATHS
    min_delay: int = 1
    max_delay: int | None = None
    action_chunk_size: int = _model.ModelConfig().action_chunk_size
    batch_size: int = 8192
    seed: int = 0
    max_samples_per_level: int | None = None
    num_partitions: int = 1
    partition_index: int = 0
    overwrite: bool = False
    compressed: bool = False


def _level_name(level_path: str) -> str:
    return level_path.replace("/", "_").replace(".json", "")


def _dict_like(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"Unsupported object type: {type(obj)}")


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        value = obj.get(key, default)
    else:
        value = getattr(obj, key, default)
    return default if value is None else value


def _load_wm_checkpoint(path: str) -> tuple[dict[str, Any], wm_runtime.NormalizationStats, dict[str, Any]]:
    with pathlib.Path(path).open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected checkpoint payload: {type(payload)}")
    if "model_state_dict" not in payload:
        raise KeyError(f"{path} does not contain `model_state_dict`")
    stats_dict = _dict_like(payload["normalization_stats"])
    stats = wm_runtime.NormalizationStats(
        obs_mean=stats_dict["obs_mean"],
        obs_std=stats_dict["obs_std"],
        action_mean=stats_dict["action_mean"],
        action_std=stats_dict["action_std"],
    )
    return payload["model_state_dict"], stats, _dict_like(payload.get("config", {}))


def _ensure_array(x: Any) -> jax.Array:
    return jnp.asarray(x, dtype=jnp.float32)


def _build_wm_policy_obs(
    obs: jax.Array,
    obs_future_sim: jax.Array,
    action_chunk: jax.Array,
    delay: int,
    robot_mask: jax.Array,
    world_model: wm_runtime.PrefixActionMLP,
    wm_stats: wm_runtime.NormalizationStats,
    wm_max_delay: int,
    delay_normalization_max: int,
) -> jax.Array:
    if delay <= 0:
        obs_env_wm = obs
    else:
        horizon = wm_max_delay
        prefix = action_chunk[:, : min(action_chunk.shape[1], horizon)]
        if prefix.shape[1] < horizon:
            prefix = jnp.concatenate(
                [
                    prefix,
                    jnp.zeros((prefix.shape[0], horizon - prefix.shape[1], prefix.shape[2]), dtype=prefix.dtype),
                ],
                axis=1,
            )
        delay_idx = jnp.full((obs.shape[0],), min(delay, wm_max_delay), dtype=jnp.int32)
        action_mask = wm_runtime.build_action_prefix_mask(delay_idx, horizon)
        delay_feat = wm_runtime.build_delay_features(
            delay_idx,
            delay_normalization_max=delay_normalization_max,
        )

        obs_mean = _ensure_array(wm_stats.obs_mean)
        obs_std = _ensure_array(wm_stats.obs_std)
        action_mean = _ensure_array(wm_stats.action_mean)
        action_std = _ensure_array(wm_stats.action_std)

        obs_n = (obs - obs_mean) / obs_std
        action_seq_n = (prefix - action_mean) / action_std
        pred_target_n = world_model(obs_n, action_seq_n, action_mask, delay_feat)
        obs_env_wm = pred_target_n * obs_std + obs_mean

    return jnp.where(robot_mask[None, :], obs_future_sim, obs_env_wm)


def _build_valid_flat_indices(done: np.ndarray, delay: int, action_chunk_size: int) -> np.ndarray:
    """Valid starts whose WM prefix and target action chunk do not cross episode boundaries."""
    if done.ndim != 2:
        raise ValueError(f"Expected done with shape [T, E], got {done.shape}")
    num_steps, num_envs = done.shape
    window = delay + action_chunk_size
    start_count = num_steps - window + 1
    if start_count <= 0:
        raise ValueError(
            f"Not enough steps for delay={delay}, action_chunk_size={action_chunk_size}, num_steps={num_steps}"
        )

    done_i32 = done.astype(np.int32)
    prefix = np.concatenate([np.zeros((1, num_envs), dtype=np.int32), np.cumsum(done_i32, axis=0)], axis=0)
    starts = np.arange(start_count, dtype=np.int64)
    valid = (prefix[starts + window] - prefix[starts]) == 0

    # Flatten in env-major order so idx + arange(H) stays within the same environment trajectory.
    env_idx, time_idx = np.nonzero(valid.T)
    return (env_idx.astype(np.int64) * num_steps + time_idx.astype(np.int64)).astype(np.int64)


def _sample_valid_indices(
    valid_flat: np.ndarray,
    max_samples: int | None,
    seed: int,
) -> np.ndarray:
    if max_samples is None or valid_flat.shape[0] <= max_samples:
        return valid_flat
    rng = np.random.default_rng(seed)
    chosen = rng.choice(valid_flat.shape[0], size=max_samples, replace=False)
    return valid_flat[chosen]


def _save_npz(path: pathlib.Path, compressed: bool, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)


def main(config: Config) -> None:
    if config.min_delay <= 0:
        raise ValueError(f"min_delay must be > 0, got {config.min_delay}")
    if config.action_chunk_size <= 0:
        raise ValueError(f"action_chunk_size must be > 0, got {config.action_chunk_size}")
    if config.num_partitions <= 0:
        raise ValueError(f"num_partitions must be > 0, got {config.num_partitions}")
    if not (0 <= config.partition_index < config.num_partitions):
        raise ValueError(
            f"partition_index must be in [0, {config.num_partitions}), got {config.partition_index}"
        )

    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wm_state_dict, wm_stats, wm_config = _load_wm_checkpoint(config.wm_checkpoint_path)
    wm_max_delay = int(_get_field(wm_config, "max_delay", _get_field(wm_config, "max_rollout_steps", 0)))
    if wm_max_delay <= 0:
        raise ValueError(f"Could not infer a positive WM horizon from {config.wm_checkpoint_path}")
    max_delay = config.max_delay or wm_max_delay
    if config.min_delay > max_delay:
        raise ValueError(f"Require min_delay <= max_delay, got {config.min_delay} > {max_delay}")
    if max_delay > wm_max_delay:
        raise ValueError(f"max_delay={max_delay} exceeds WM horizon {wm_max_delay}")
    all_delays = list(range(config.min_delay, max_delay + 1))
    selected_delays = [
        delay for offset, delay in enumerate(all_delays) if offset % config.num_partitions == config.partition_index
    ]
    if not selected_delays:
        raise ValueError(
            f"Partition {config.partition_index}/{config.num_partitions} has no delays from {all_delays}"
        )
    print(f"All delays: {all_delays}")
    print(f"Selected delays for partition {config.partition_index}/{config.num_partitions}: {selected_delays}")

    metadata = {
        "config": dataclasses.asdict(config),
        "wm_config": wm_config,
        "wm_max_delay": wm_max_delay,
        "all_delays": all_delays,
        "selected_delays": selected_delays,
        "format": {
            "obs": "[N, obs_dim] synthetic policy observations",
            "action_chunk": "[N, action_chunk_size, action_dim] expert chunks starting after delay",
            "source_time": "[N] original time index t",
            "source_env": "[N] original environment index",
        },
    }
    manifest_name = (
        "manifest.json"
        if config.num_partitions == 1
        else f"manifest_partition_{config.partition_index:02d}_of_{config.num_partitions:02d}.json"
    )
    with (output_dir / manifest_name).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for level_idx, level_path in enumerate(config.level_paths):
        level_name = _level_name(level_path)
        npz_path = pathlib.Path(config.run_path) / "data" / f"{level_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npz_path}")

        print(f"Loading {level_name}")
        with np.load(npz_path) as data:
            obs = data["obs"].astype(np.float32)
            action = data["action"].astype(np.float32)
            done = data["done"].astype(bool)

        num_steps, num_envs, obs_dim = obs.shape
        action_dim = action.shape[-1]
        robot_mask = jnp.asarray(compute_robot_indices.compute_robot_mask(level_path, obs_dim))

        world_model = wm_runtime.PrefixActionMLP(
            obs_dim=obs_dim,
            action_dim=action_dim,
            horizon=wm_max_delay,
            hidden_dim=int(_get_field(wm_config, "hidden_dim", 512)),
            num_layers=int(_get_field(wm_config, "num_layers", 4)),
            delay_feature_dim=wm_runtime.get_delay_feature_dim(),
            rngs=nnx.Rngs(0),
        )
        wm_graphdef, wm_state = nnx.split(world_model)
        wm_state.replace_by_pure_dict(wm_state_dict)
        world_model = nnx.merge(wm_graphdef, wm_state)
        delay_normalization_max = int(_get_field(wm_config, "delay_normalization_max", wm_max_delay))

        for delay in selected_delays:
            @jax.jit
            def synthesize_obs_batch(
                obs_batch: jax.Array,
                obs_future_batch: jax.Array,
                prefix_batch: jax.Array,
            ) -> jax.Array:
                return _build_wm_policy_obs(
                    obs=obs_batch,
                    obs_future_sim=obs_future_batch,
                    action_chunk=prefix_batch,
                    delay=delay,
                    robot_mask=robot_mask,
                    world_model=world_model,
                    wm_stats=wm_stats,
                    wm_max_delay=wm_max_delay,
                    delay_normalization_max=delay_normalization_max,
                )

            out_path = output_dir / f"delay_{delay:02d}" / "data" / f"{level_name}.npz"
            if out_path.exists() and not config.overwrite:
                print(f"Skipping existing {out_path}")
                continue

            valid_flat = _build_valid_flat_indices(done, delay, config.action_chunk_size)
            valid_flat = _sample_valid_indices(
                valid_flat,
                config.max_samples_per_level,
                config.seed + 1009 * level_idx + delay,
            )
            if valid_flat.shape[0] == 0:
                raise ValueError(f"No valid samples for {level_name} delay={delay}")

            source_env = (valid_flat // num_steps).astype(np.int32)
            source_time = (valid_flat % num_steps).astype(np.int32)
            num_samples = valid_flat.shape[0]

            obs_out = np.empty((num_samples, obs_dim), dtype=np.float32)
            action_chunk_out = np.empty((num_samples, config.action_chunk_size, action_dim), dtype=np.float32)
            offsets_prefix = np.arange(delay, dtype=np.int64)
            offsets_chunk = np.arange(config.action_chunk_size, dtype=np.int64)

            pbar = tqdm.tqdm(
                range(0, num_samples, config.batch_size),
                desc=f"{level_name} delay={delay}",
                dynamic_ncols=True,
            )
            for start in pbar:
                end = min(start + config.batch_size, num_samples)
                t_idx = source_time[start:end].astype(np.int64)
                e_idx = source_env[start:end].astype(np.int64)

                obs_batch = obs[t_idx, e_idx]
                obs_future_batch = obs[t_idx + delay, e_idx]
                prefix_batch = action[t_idx[:, None] + offsets_prefix[None, :], e_idx[:, None]]
                action_chunk = action[t_idx[:, None] + delay + offsets_chunk[None, :], e_idx[:, None]]

                obs_wm = synthesize_obs_batch(
                    jnp.asarray(obs_batch),
                    jnp.asarray(obs_future_batch),
                    jnp.asarray(prefix_batch),
                )
                obs_out[start:end] = np.asarray(jax.device_get(obs_wm), dtype=np.float32)
                action_chunk_out[start:end] = action_chunk.astype(np.float32)

            _save_npz(
                out_path,
                config.compressed,
                obs=obs_out,
                action_chunk=action_chunk_out,
                delay=np.asarray(delay, dtype=np.int32),
                source_time=source_time,
                source_env=source_env,
            )
            print(f"Saved {out_path} ({num_samples:,} samples)")


if __name__ == "__main__":
    tyro.cli(main)
