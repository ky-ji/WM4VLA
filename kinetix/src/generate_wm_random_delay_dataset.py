"""Generate one mixed-delay offline policy dataset from an env-only world model.

Each saved sample has its own randomly sampled delay:
  policy_obs = robot(o_{t+d}) + env(WM(o_t, a_t ... a_{t+d-1}, d))
  action_chunk = a_{t+d : t+d+H}
For d = 0, policy_obs is the original observation o_t.

Example:
CUDA_VISIBLE_DEVICES=0 uv run src/generate_wm_random_delay_dataset.py \
  --config.run-path ./expert \
  --config.wm-checkpoint-path ./outputs/train/action_sequence_temporal_mlp/checkpoints/best.pkl \
  --config.output-dir ./outputs/offline_dataset/random_delay_dataset_chunk16_d0_12 \
  --config.min-delay 0 \
  --config.max-delay 12 \
  --config.action-chunk-size 16 \
  --config.num-samples-per-level 200000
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
    output_dir: str = "wm_policy_data/random_delay_dataset"
    level_paths: Sequence[str] = DEFAULT_LEVEL_PATHS
    min_delay: int = 0
    max_delay: int | None = 12
    action_chunk_size: int = _model.ModelConfig().action_chunk_size
    num_samples_per_level: int = 200_000
    batch_size: int = 8192
    seed: int = 0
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


def _build_wm_policy_obs_batch(
    obs: jax.Array,
    obs_future_sim: jax.Array,
    action_prefix: jax.Array,
    delay_idx: jax.Array,
    robot_mask: jax.Array,
    world_model: wm_runtime.PrefixActionMLP,
    wm_stats: wm_runtime.NormalizationStats,
    delay_normalization_max: int,
) -> jax.Array:
    horizon = action_prefix.shape[1]
    wm_delay_idx = jnp.maximum(delay_idx, 1)
    action_mask = wm_runtime.build_action_prefix_mask(wm_delay_idx, horizon)
    delay_feat = wm_runtime.build_delay_features(
        wm_delay_idx,
        delay_normalization_max=delay_normalization_max,
    )

    obs_mean = _ensure_array(wm_stats.obs_mean)
    obs_std = _ensure_array(wm_stats.obs_std)
    action_mean = _ensure_array(wm_stats.action_mean)
    action_std = _ensure_array(wm_stats.action_std)

    obs_n = (obs - obs_mean) / obs_std
    action_seq_n = (action_prefix - action_mean) / action_std
    pred_target_n = world_model(obs_n, action_seq_n, action_mask, delay_feat)
    obs_env_wm = pred_target_n * obs_std + obs_mean
    obs_env_wm = jnp.where(delay_idx[:, None] > 0, obs_env_wm, obs)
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
    env_idx, time_idx = np.nonzero(valid.T)
    return (env_idx.astype(np.int64) * num_steps + time_idx.astype(np.int64)).astype(np.int64)


def _sample_sources_by_delay(
    valid_by_delay: dict[int, np.ndarray],
    delays: Sequence[int],
    num_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    delays_arr = np.asarray(delays, dtype=np.int32)
    sampled_delay = rng.choice(delays_arr, size=num_samples, replace=True)
    sampled_flat = np.empty((num_samples,), dtype=np.int64)
    for delay in np.unique(sampled_delay):
        positions = np.nonzero(sampled_delay == delay)[0]
        valid_flat = valid_by_delay[int(delay)]
        if valid_flat.shape[0] == 0:
            raise ValueError(f"No valid samples for delay={delay}")
        chosen = rng.integers(0, valid_flat.shape[0], size=positions.shape[0])
        sampled_flat[positions] = valid_flat[chosen]
    return sampled_delay, sampled_flat


def _save_npz(path: pathlib.Path, compressed: bool, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)


def main(config: Config) -> None:
    if config.min_delay < 0:
        raise ValueError(f"min_delay must be >= 0, got {config.min_delay}")
    if config.action_chunk_size <= 0:
        raise ValueError(f"action_chunk_size must be > 0, got {config.action_chunk_size}")
    if config.num_samples_per_level <= 0:
        raise ValueError(f"num_samples_per_level must be > 0, got {config.num_samples_per_level}")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {config.batch_size}")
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
    max_delay = config.max_delay if config.max_delay is not None else wm_max_delay
    if config.min_delay > max_delay:
        raise ValueError(f"Require min_delay <= max_delay, got {config.min_delay} > {max_delay}")
    if max_delay > wm_max_delay:
        raise ValueError(f"max_delay={max_delay} exceeds WM horizon {wm_max_delay}")
    delays = list(range(config.min_delay, max_delay + 1))

    selected_level_paths = [
        level_path
        for level_idx, level_path in enumerate(config.level_paths)
        if level_idx % config.num_partitions == config.partition_index
    ]
    if not selected_level_paths:
        raise ValueError(
            f"Partition {config.partition_index}/{config.num_partitions} has no levels from "
            f"{list(config.level_paths)}"
        )

    metadata = {
        "config": dataclasses.asdict(config),
        "wm_config": wm_config,
        "wm_max_delay": wm_max_delay,
        "delays": delays,
        "selected_level_paths": selected_level_paths,
        "format": {
            "obs": "[N, obs_dim] synthetic policy observations",
            "action_chunk": "[N, action_chunk_size, action_dim] expert chunks starting after sampled delay",
            "delay": "[N] sampled delay for each sample",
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

    delay_normalization_max = int(_get_field(wm_config, "delay_normalization_max", wm_max_delay))

    for level_path in selected_level_paths:
        level_name = _level_name(level_path)
        out_path = output_dir / "data" / f"{level_name}.npz"
        if out_path.exists() and not config.overwrite:
            print(f"Skipping existing {out_path}")
            continue

        npz_path = pathlib.Path(config.run_path) / "data" / f"{level_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npz_path}")

        print(f"Loading {level_name}")
        with np.load(npz_path) as data:
            obs = data["obs"].astype(np.float32)
            action = data["action"].astype(np.float32)
            done = data["done"].astype(bool)

        num_steps, _, obs_dim = obs.shape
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

        @jax.jit
        def synthesize_obs_batch(
            obs_batch: jax.Array,
            obs_future_batch: jax.Array,
            prefix_batch: jax.Array,
            delay_batch: jax.Array,
        ) -> jax.Array:
            return _build_wm_policy_obs_batch(
                obs=obs_batch,
                obs_future_sim=obs_future_batch,
                action_prefix=prefix_batch,
                delay_idx=delay_batch,
                robot_mask=robot_mask,
                world_model=world_model,
                wm_stats=wm_stats,
                delay_normalization_max=delay_normalization_max,
            )

        valid_by_delay = {
            delay: _build_valid_flat_indices(done, delay, config.action_chunk_size) for delay in delays
        }
        sampled_delay, sampled_flat = _sample_sources_by_delay(
            valid_by_delay,
            delays,
            config.num_samples_per_level,
            config.seed + 1009 * config.level_paths.index(level_path),
        )
        source_env = (sampled_flat // num_steps).astype(np.int32)
        source_time = (sampled_flat % num_steps).astype(np.int32)

        obs_out = np.empty((config.num_samples_per_level, obs_dim), dtype=np.float32)
        action_chunk_out = np.empty(
            (config.num_samples_per_level, config.action_chunk_size, action_dim),
            dtype=np.float32,
        )
        offsets_chunk = np.arange(config.action_chunk_size, dtype=np.int64)

        for start in tqdm.tqdm(
            range(0, config.num_samples_per_level, config.batch_size),
            desc=f"{level_name} random-delay",
            dynamic_ncols=True,
        ):
            end = min(start + config.batch_size, config.num_samples_per_level)
            t_idx = source_time[start:end].astype(np.int64)
            e_idx = source_env[start:end].astype(np.int64)
            d_idx = sampled_delay[start:end].astype(np.int64)

            obs_batch = obs[t_idx, e_idx]
            obs_future_batch = obs[t_idx + d_idx, e_idx]
            prefix_batch = np.zeros((end - start, wm_max_delay, action_dim), dtype=np.float32)
            for delay in np.unique(d_idx):
                positions = np.nonzero(d_idx == delay)[0]
                offsets_prefix = np.arange(delay, dtype=np.int64)
                prefix_batch[positions, :delay] = action[
                    t_idx[positions, None] + offsets_prefix[None, :],
                    e_idx[positions, None],
                ]
            action_chunk = action[t_idx[:, None] + d_idx[:, None] + offsets_chunk[None, :], e_idx[:, None]]

            obs_wm = synthesize_obs_batch(
                jnp.asarray(obs_batch),
                jnp.asarray(obs_future_batch),
                jnp.asarray(prefix_batch),
                jnp.asarray(d_idx, dtype=jnp.int32),
            )
            obs_out[start:end] = np.asarray(jax.device_get(obs_wm), dtype=np.float32)
            action_chunk_out[start:end] = action_chunk.astype(np.float32)

        _save_npz(
            out_path,
            config.compressed,
            obs=obs_out,
            action_chunk=action_chunk_out,
            delay=sampled_delay.astype(np.int32),
            source_time=source_time,
            source_env=source_env,
        )
        print(f"Saved {out_path} ({config.num_samples_per_level:,} samples)")


if __name__ == "__main__":
    tyro.cli(main)
