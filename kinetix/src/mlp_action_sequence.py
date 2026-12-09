"""
完整动作前缀 + MLP world model 训练脚本（env-only loss）。

示例：
CUDA_VISIBLE_DEVICES=0 uv run src/mlp_action_sequence.py \
  --config.run-path ./expert \
  --config.output-dir ./wm-output/mlp_action_sequence_env_only/smoke \
  --config.num-epochs 3 \
  --config.batch-size 2048 \
  --config.max-train-samples 200000 \
  --config.max-val-samples 50000 \
  --config.min-delay 1 \
  --config.max-delay 8
"""

import dataclasses
import json
import pathlib
import pickle
from typing import Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import tyro

import compute_robot_indices
import train_world_model_symbolic as wm


DEFAULT_LEVEL_PATHS = wm.Config(run_path=".").level_paths


@dataclasses.dataclass(frozen=True)
class Config:
    run_path: str
    level_paths: Sequence[str] = DEFAULT_LEVEL_PATHS
    output_dir: str = "wm-output/mlp_action_sequence_env_only/default"
    seed: int = 0
    num_epochs: int = 50
    batch_size: int = 4096
    val_batch_size: int = 8192
    val_ratio: float = 0.05
    hidden_dim: int = 512
    num_layers: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_norm_clip: float = 10.0
    checkpoint_interval: int = 5
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    min_delay: int = 1
    max_delay: int = 8
    delay_embed_dim: int = 32
    delay_max_period: float = 10.0
    max_stats_samples: int = 1_000_000


class PrefixActionMLP(nnx.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        hidden_dim: int,
        num_layers: int,
        delay_feature_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")
        if delay_feature_dim <= 0:
            raise ValueError(f"delay_feature_dim must be > 0, got {delay_feature_dim}")
        if horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {horizon}")

        input_dim = obs_dim + horizon * action_dim + horizon + delay_feature_dim
        self.in_layer = nnx.Linear(input_dim, hidden_dim, rngs=rngs)
        self.hidden_layers = [nnx.Linear(hidden_dim, hidden_dim, rngs=rngs) for _ in range(num_layers - 2)]
        self.out_layer = nnx.Linear(hidden_dim, obs_dim, rngs=rngs)
        self.horizon = horizon
        self.action_dim = action_dim

    def __call__(
        self,
        obs: jax.Array,
        action_seq: jax.Array,
        action_mask: jax.Array,
        delay_feat: jax.Array,
    ) -> jax.Array:
        if delay_feat.ndim == obs.ndim - 1:
            delay_feat = delay_feat[..., None]
        flat_action = action_seq.reshape(obs.shape[0], self.horizon * self.action_dim)
        x = jnp.concatenate([obs, flat_action, action_mask, delay_feat], axis=-1)
        x = nnx.silu(self.in_layer(x))
        for layer in self.hidden_layers:
            x = nnx.silu(layer(x))
        return self.out_layer(x)


def build_action_prefix_mask(delay_idx: jax.Array, horizon: int) -> jax.Array:
    positions = jnp.arange(horizon, dtype=delay_idx.dtype)[None, :]
    return (positions < delay_idx[:, None]).astype(jnp.float32)


def save_checkpoint(
    checkpoint_path: pathlib.Path,
    graphdef: nnx.GraphDef[tuple[PrefixActionMLP, nnx.Optimizer]],
    train_state: nnx.State,
    stats: wm.NormalizationStats,
    config: Config,
    epoch: int,
    metrics: dict[str, float],
):
    model, _ = nnx.merge(graphdef, train_state)
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "train_loss": metrics["train_loss"],
        "val_loss": metrics["val_env_mse_single_sample"],
        "config": dataclasses.asdict(config),
        "model_state_dict": nnx.state(model).to_pure_dict(),
        "normalization_stats": {
            "obs_mean": stats.obs_mean,
            "obs_std": stats.obs_std,
            "action_mean": stats.action_mean,
            "action_std": stats.action_std,
        },
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("wb") as f:
        pickle.dump(payload, f)


def _level_name(level_path: str) -> str:
    return level_path.replace("/", "_").replace(".json", "")


def load_trajectories_with_env_masks(
    config: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_all, action_all, done_all, env_mask_all = [], [], [], []
    data_root = pathlib.Path(config.run_path) / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_root}")

    for level_path in config.level_paths:
        npz_path = data_root / f"{_level_name(level_path)}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npz_path}")
        with np.load(npz_path) as data:
            obs = np.swapaxes(data["obs"].astype(np.float32), 0, 1)
            action = np.swapaxes(data["action"].astype(np.float32), 0, 1)
            done = np.swapaxes(data["done"].astype(bool), 0, 1)
        env_mask = np.logical_not(
            np.asarray(compute_robot_indices.compute_robot_mask(level_path, obs.shape[-1]), dtype=bool)
        )
        env_mask = np.broadcast_to(env_mask[None, :], (obs.shape[0], obs.shape[-1]))
        obs_all.append(obs)
        action_all.append(action)
        done_all.append(done)
        env_mask_all.append(env_mask)

    obs_all = np.concatenate(obs_all, axis=0)
    action_all = np.concatenate(action_all, axis=0)
    done_all = np.concatenate(done_all, axis=0)
    env_mask_all = np.concatenate(env_mask_all, axis=0)
    return obs_all, action_all, done_all, env_mask_all


def main(config: Config):
    if config.min_delay <= 0:
        raise ValueError(f"min_delay must be > 0, got {config.min_delay}")
    if config.max_delay <= 0:
        raise ValueError(f"max_delay must be > 0, got {config.max_delay}")
    if config.min_delay > config.max_delay:
        raise ValueError(f"Require min_delay <= max_delay, got {config.min_delay} > {config.max_delay}")

    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    obs, action, done, env_mask = load_trajectories_with_env_masks(config)
    num_traj, num_steps, obs_dim = obs.shape
    action_dim = action.shape[-1]
    print(f"Loaded trajectories: {num_traj:,}")
    print(f"steps_per_traj={num_steps}, obs_dim={obs_dim}, action_dim={action_dim}")

    valid_rollout_idx, rollout_start_count = wm.build_valid_start_indices(done, config.max_delay)
    train_idx, val_idx = wm.split_indices(valid_rollout_idx, config.val_ratio, config.seed)
    train_idx = wm.maybe_subsample(train_idx, config.max_train_samples, config.seed + 1)
    val_idx = wm.maybe_subsample(val_idx, config.max_val_samples, config.seed + 2)
    print(f"Train rollout samples: {train_idx.shape[0]:,}")
    print(f"Val rollout samples: {val_idx.shape[0]:,}")

    valid_one_step_idx, one_step_start_count = wm.build_valid_start_indices(done, 1)
    stats_obs, stats_action, stats_next_obs = wm.gather_one_step_samples(
        obs=obs,
        action=action,
        flat_idx=valid_one_step_idx,
        start_count=one_step_start_count,
        max_samples=config.max_stats_samples,
        seed=config.seed + 3,
    )
    stats = wm.compute_normalization_stats(stats_obs, stats_action, stats_next_obs)
    with (output_dir / "normalization_stats.pkl").open("wb") as f:
        pickle.dump(stats, f)

    obs_mean = jnp.asarray(stats.obs_mean)
    obs_std = jnp.asarray(stats.obs_std)
    action_mean = jnp.asarray(stats.action_mean)
    action_std = jnp.asarray(stats.action_std)
    delay_feature_dim = wm.get_delay_feature_dim(config.delay_embed_dim)
    print(
        f"Delay config: range=[{config.min_delay}, {config.max_delay}], "
        f"encoding=sincos, feature_dim={delay_feature_dim}"
    )

    rng = jax.random.key(config.seed)
    rng, init_key = jax.random.split(rng)
    model = PrefixActionMLP(
        obs_dim=obs_dim,
        action_dim=action_dim,
        horizon=config.max_delay,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        delay_feature_dim=delay_feature_dim,
        rngs=nnx.Rngs(init_key),
    )
    optimizer = nnx.Optimizer(
        model,
        optax.chain(
            optax.clip_by_global_norm(config.grad_norm_clip),
            optax.adamw(config.learning_rate, weight_decay=config.weight_decay),
        ),
    )
    graphdef, train_state = nnx.split((model, optimizer))

    @jax.jit
    def train_step(
        train_state: nnx.State,
        obs_batch: jax.Array,
        action_seq_batch: jax.Array,
        target_obs_seq_batch: jax.Array,
        env_mask_batch: jax.Array,
        delay_idx_batch: jax.Array,
    ) -> tuple[nnx.State, dict[str, jax.Array]]:
        model_obj, optimizer_obj = nnx.merge(graphdef, train_state)

        def loss_fn(world_model: PrefixActionMLP):
            delay_feat = wm.build_delay_features(
                delay_idx_batch,
                delay_embed_dim=config.delay_embed_dim,
                delay_max_period=config.delay_max_period,
            )
            action_mask = build_action_prefix_mask(delay_idx_batch, config.max_delay)
            gather_idx = (delay_idx_batch - 1)[:, None, None]
            target_obs = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)

            obs_n = (obs_batch - obs_mean) / obs_std
            action_seq_n = (action_seq_batch - action_mean) / action_std
            target_n = (target_obs - obs_mean) / obs_std
            masked_action_seq_n = action_seq_n * action_mask[..., None]

            pred_target_n = world_model(obs_n, masked_action_seq_n, action_mask, delay_feat)
            env_mask_f = env_mask_batch.astype(pred_target_n.dtype)
            env_count = jnp.maximum(jnp.sum(env_mask_f, axis=-1), 1.0)
            per_sample_loss = jnp.sum(jnp.square(pred_target_n - target_n) * env_mask_f, axis=-1) / env_count
            return jnp.mean(per_sample_loss)

        loss, grads = nnx.value_and_grad(loss_fn)(model_obj)
        optimizer_obj.update(grads)
        _, next_train_state = nnx.split((model_obj, optimizer_obj))
        return next_train_state, {"loss": loss, "grad_norm": optax.global_norm(grads)}

    @jax.jit
    def eval_step(
        train_state: nnx.State,
        obs_batch: jax.Array,
        action_seq_batch: jax.Array,
        target_obs_seq_batch: jax.Array,
        env_mask_batch: jax.Array,
        delay_idx_batch: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        model_obj, _ = nnx.merge(graphdef, train_state)
        delay_feat = wm.build_delay_features(
            delay_idx_batch,
            delay_embed_dim=config.delay_embed_dim,
            delay_max_period=config.delay_max_period,
        )
        action_mask = build_action_prefix_mask(delay_idx_batch, config.max_delay)
        gather_idx = (delay_idx_batch - 1)[:, None, None]
        target_obs = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)

        obs_n = (obs_batch - obs_mean) / obs_std
        action_seq_n = (action_seq_batch - action_mean) / action_std
        masked_action_seq_n = action_seq_n * action_mask[..., None]

        pred_target_n = model_obj(obs_n, masked_action_seq_n, action_mask, delay_feat)
        pred_target = pred_target_n * obs_std + obs_mean
        full_mse = jnp.mean(jnp.square(pred_target - target_obs), axis=-1)

        env_mask_f = env_mask_batch.astype(pred_target.dtype)
        env_count = jnp.maximum(jnp.sum(env_mask_f, axis=-1), 1.0)
        env_mse = jnp.sum(jnp.square(pred_target - target_obs) * env_mask_f, axis=-1) / env_count
        return full_mse, env_mse

    def gather_rollout_batch(flat_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        traj_idx = (flat_idx // rollout_start_count).astype(np.int64)
        t_idx = (flat_idx % rollout_start_count).astype(np.int64)
        offsets = np.arange(config.max_delay, dtype=np.int64)[None, :]
        obs_batch = obs[traj_idx, t_idx]
        action_seq_batch = action[traj_idx[:, None], t_idx[:, None] + offsets]
        target_obs_seq_batch = obs[traj_idx[:, None], t_idx[:, None] + offsets + 1]
        env_mask_batch = env_mask[traj_idx]
        return obs_batch, action_seq_batch, target_obs_seq_batch, env_mask_batch

    metrics_path = output_dir / "metrics.jsonl"
    best_val = float("inf")
    num_train = train_idx.shape[0]
    num_val = val_idx.shape[0]
    eval_delays = range(config.min_delay, config.max_delay + 1)

    for epoch in tqdm.tqdm(range(config.num_epochs), dynamic_ncols=True):
        perm = np.random.default_rng(config.seed + 10_000 + epoch).permutation(num_train)
        train_losses = []
        grad_norms = []
        sampled_delays = []

        for start in range(0, num_train, config.batch_size):
            idx = train_idx[perm[start : start + config.batch_size]]
            obs_batch_np, action_seq_batch_np, target_obs_seq_batch_np, env_mask_batch_np = gather_rollout_batch(idx)
            delays_np = np.random.default_rng(config.seed + 20_000 + epoch + start).integers(
                config.min_delay, config.max_delay + 1, size=obs_batch_np.shape[0]
            )

            train_state, info = train_step(
                train_state=train_state,
                obs_batch=jnp.asarray(obs_batch_np),
                action_seq_batch=jnp.asarray(action_seq_batch_np),
                target_obs_seq_batch=jnp.asarray(target_obs_seq_batch_np),
                env_mask_batch=jnp.asarray(env_mask_batch_np),
                delay_idx_batch=jnp.asarray(delays_np),
            )
            train_losses.append(float(info["loss"]))
            grad_norms.append(float(info["grad_norm"]))
            sampled_delays.append(float(np.mean(delays_np)))

        val_obs_mse_sum = 0.0
        val_env_mse_sum = 0.0
        val_count = 0
        val_delay_sum = 0.0
        per_delay_metrics = []
        for delay in eval_delays:
            delay_obs_mse_sum = 0.0
            delay_env_mse_sum = 0.0
            delay_count = 0
            for start in range(0, num_val, config.val_batch_size):
                idx = val_idx[start : min(start + config.val_batch_size, num_val)]
                obs_batch_np, action_seq_batch_np, target_obs_seq_batch_np, env_mask_batch_np = gather_rollout_batch(idx)
                delays_np = np.full((obs_batch_np.shape[0],), delay, dtype=np.int32)
                obs_mse_arr, env_mse_arr = jax.device_get(
                    eval_step(
                        train_state=train_state,
                        obs_batch=jnp.asarray(obs_batch_np),
                        action_seq_batch=jnp.asarray(action_seq_batch_np),
                        target_obs_seq_batch=jnp.asarray(target_obs_seq_batch_np),
                        env_mask_batch=jnp.asarray(env_mask_batch_np),
                        delay_idx_batch=jnp.asarray(delays_np),
                    )
                )
                delay_obs_mse_sum += float(np.sum(np.asarray(obs_mse_arr)))
                delay_env_mse_sum += float(np.sum(np.asarray(env_mse_arr)))
                delay_count += int(obs_mse_arr.shape[0])

            delay_obs_mse = delay_obs_mse_sum / max(delay_count, 1)
            delay_env_mse = delay_env_mse_sum / max(delay_count, 1)
            per_delay_metrics.append(
                {
                    "delay": delay,
                    "val_obs_mse_single_sample": delay_obs_mse,
                    "val_obs_mse_multi_sample": delay_obs_mse,
                    "val_env_mse_single_sample": delay_env_mse,
                    "val_env_mse_multi_sample": delay_env_mse,
                    "num_samples": delay_count,
                }
            )
            val_obs_mse_sum += delay_obs_mse_sum
            val_env_mse_sum += delay_env_mse_sum
            val_count += delay_count
            val_delay_sum += delay * delay_count

        epoch_train_loss = float(np.mean(train_losses))
        epoch_grad_norm = float(np.mean(grad_norms))
        metrics = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "train_grad_norm": epoch_grad_norm,
            "train_mean_delay": float(np.mean(sampled_delays)),
            "val_obs_mse_single_sample": val_obs_mse_sum / max(val_count, 1),
            "val_obs_mse_multi_sample": val_obs_mse_sum / max(val_count, 1),
            "val_env_mse_single_sample": val_env_mse_sum / max(val_count, 1),
            "val_env_mse_multi_sample": val_env_mse_sum / max(val_count, 1),
            "val_mean_delay": val_delay_sum / max(val_count, 1),
            "val_num_samples_per_condition": 1,
            "val_per_delay": per_delay_metrics,
        }
        print(json.dumps(metrics))
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")

        if metrics["val_env_mse_single_sample"] < best_val:
            best_val = metrics["val_env_mse_single_sample"]
            save_checkpoint(output_dir / "checkpoints" / "best.pkl", graphdef, train_state, stats, config, epoch, metrics)

        if (epoch + 1) % config.checkpoint_interval == 0 or epoch == config.num_epochs - 1:
            save_checkpoint(
                output_dir / "checkpoints" / f"epoch_{epoch:04d}.pkl",
                graphdef,
                train_state,
                stats,
                config,
                epoch,
                metrics,
            )

    save_checkpoint(output_dir / "checkpoints" / "last.pkl", graphdef, train_state, stats, config, config.num_epochs - 1, metrics)
    print("Training finished.")
    print(f"Best validation env-only loss: {best_val:.6f}")
    print(f"Checkpoints saved to: {output_dir / 'checkpoints'}")


if __name__ == "__main__":
    tyro.cli(main)
