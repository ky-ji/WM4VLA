"""
正式训练：
CUDA_VISIBLE_DEVICES=6 uv run src/train_world_model_symbolic.py \
  --config.run-path ./expert \
  --config.output-dir ./wm-output/logs-bc-wm4vla-wm/multi_delay_sincos_concat/full \
  --config.num-epochs 50 \
  --config.min-delay 1 \
  --config.max-delay 8 \
  --config.batch-size 8192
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


@dataclasses.dataclass(frozen=True)
class Config:
    run_path: str
    level_paths: Sequence[str] = (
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
    output_dir: str = "wm-output/logs-bc-wm4vla-wm/multi_delay_sincos_concat/default"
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
    # Delay d is sampled from [min_delay, max_delay] per sample.
    # Model target is o_{t+d} with input action a_{t+d-1}.
    min_delay: int = 1
    max_delay: int = 8
    # Delay feature config (fixed to sin/cos embedding).
    delay_embed_dim: int = 32
    # For small integer delays (e.g. d∈[1,8]), 1e4 makes most sin/cos dims near-constant; use ~max_delay..10.
    delay_max_period: float = 10.0
    # One-step transitions used to estimate normalization statistics.
    max_stats_samples: int = 1_000_000


@dataclasses.dataclass(frozen=True)
class NormalizationStats:
    obs_mean: np.ndarray
    obs_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    # NOTE: We previously used delta normalization for multi-step rollouts.
    # The current WM4VLA skip model directly regresses a future observation,
    # so we keep only obs/action normalization stats.


class WorldModel(nnx.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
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
        # Main trunk consumes normalized (obs_t, action_{t+d-1}, delay_sincos(d)).
        self.in_layer = nnx.Linear(obs_dim + action_dim + delay_feature_dim, hidden_dim, rngs=rngs)
        self.hidden_layers = [nnx.Linear(hidden_dim, hidden_dim, rngs=rngs) for _ in range(num_layers - 2)]
        self.out_layer = nnx.Linear(hidden_dim, obs_dim, rngs=rngs)

    def __call__(self, obs: jax.Array, action: jax.Array, delay_feat: jax.Array) -> jax.Array:
        """Predict normalized target observation.

        Args:
            obs: normalized o_t, shape [..., obs_dim]
            action: normalized a_{t+d-1}, shape [..., action_dim]
            delay_feat: sin/cos delay feature vector, shape [..., F] or [...]
        Returns:
            pred_obs_norm: normalized o_{t+d}, shape [..., obs_dim]
        """
        if delay_feat.ndim == obs.ndim - 1:
            delay_feat = delay_feat[..., None]
        x = jnp.concatenate([obs, action, delay_feat], axis=-1)
        x = nnx.silu(self.in_layer(x))
        for layer in self.hidden_layers:
            x = nnx.silu(layer(x))
        return self.out_layer(x)


def get_delay_feature_dim(delay_embed_dim: int) -> int:
    if delay_embed_dim <= 0:
        raise ValueError(f"delay_embed_dim must be > 0, got {delay_embed_dim}")
    return delay_embed_dim


def build_delay_sincos_embedding(delay_idx: jax.Array, embed_dim: int, max_period: float = 10.0) -> jax.Array:
    """Diffusion-timestep style sin/cos embedding for integer delays."""
    if embed_dim <= 0:
        raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
    if max_period <= 0:
        raise ValueError(f"max_period must be > 0, got {max_period}")
    d = delay_idx.astype(jnp.float32)
    if d.ndim != 1:
        d = d.reshape(-1)
    half_dim = embed_dim // 2
    if half_dim == 0:
        return jnp.zeros((d.shape[0], 1), dtype=jnp.float32)
    if half_dim == 1:
        freqs = jnp.ones((1,), dtype=jnp.float32)
    else:
        exponent = -jnp.log(jnp.asarray(max_period, dtype=jnp.float32)) * jnp.arange(
            half_dim, dtype=jnp.float32
        ) / float(half_dim - 1)
        freqs = jnp.exp(exponent)
    args = d[:, None] * freqs[None, :]
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if embed_dim % 2 == 1:
        emb = jnp.pad(emb, ((0, 0), (0, 1)))
    return emb.astype(jnp.float32)


def build_delay_features(
    delay_idx: jax.Array,
    *,
    delay_embed_dim: int,
    delay_max_period: float,
) -> jax.Array:
    return build_delay_sincos_embedding(delay_idx, delay_embed_dim, delay_max_period)


def _level_name(level_path: str) -> str:
    return level_path.replace("/", "_").replace(".json", "")


def load_trajectories(config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_all, action_all, done_all = [], [], []
    data_root = pathlib.Path(config.run_path) / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_root}")

    for level_path in config.level_paths:
        level_name = _level_name(level_path)
        npz_path = data_root / f"{level_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {npz_path}")
        with np.load(npz_path) as data:
            # Stored as [T, E, ...]. Convert to [E, T, ...] so each row is a contiguous trajectory.
            obs = np.swapaxes(data["obs"].astype(np.float32), 0, 1)
            action = np.swapaxes(data["action"].astype(np.float32), 0, 1)
            done = np.swapaxes(data["done"].astype(bool), 0, 1)
        obs_all.append(obs)
        action_all.append(action)
        done_all.append(done)

    obs_all = np.concatenate(obs_all, axis=0)
    action_all = np.concatenate(action_all, axis=0)
    done_all = np.concatenate(done_all, axis=0)
    return obs_all, action_all, done_all


def split_indices(indices: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    n = indices.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_ratio))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return indices[train_idx], indices[val_idx]


def compute_normalization_stats(obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray) -> NormalizationStats:
    eps = 1e-6
    return NormalizationStats(
        obs_mean=obs.mean(axis=0),
        obs_std=np.maximum(obs.std(axis=0), eps),
        action_mean=action.mean(axis=0),
        action_std=np.maximum(action.std(axis=0), eps),
    )


def maybe_subsample(idx: np.ndarray, max_samples: int | None, seed: int) -> np.ndarray:
    if max_samples is None or idx.shape[0] <= max_samples:
        return idx
    rng = np.random.default_rng(seed)
    chosen = rng.choice(idx.shape[0], size=max_samples, replace=False)
    return idx[chosen]


def build_valid_start_indices(done: np.ndarray, window: int) -> tuple[np.ndarray, int]:
    # done: [num_traj, num_steps]
    num_traj, num_steps = done.shape
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    start_count = num_steps - window
    if start_count <= 0:
        raise ValueError(f"window={window} is too large for num_steps={num_steps}")

    done_i32 = done.astype(np.int32)
    prefix = np.concatenate([np.zeros((num_traj, 1), dtype=np.int32), np.cumsum(done_i32, axis=1)], axis=1)
    starts = np.arange(start_count, dtype=np.int32)
    valid = (prefix[:, starts + window] - prefix[:, starts]) == 0
    flat_idx = np.flatnonzero(valid.reshape(-1)).astype(np.int64)
    return flat_idx, start_count


def gather_one_step_samples(
    obs: np.ndarray,
    action: np.ndarray,
    flat_idx: np.ndarray,
    start_count: int,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if flat_idx.shape[0] == 0:
        raise ValueError("No valid one-step transitions found for stats.")
    if max_samples > 0 and flat_idx.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(flat_idx.shape[0], size=max_samples, replace=False)
        flat_idx = flat_idx[chosen]
    traj_idx = (flat_idx // start_count).astype(np.int64)
    t_idx = (flat_idx % start_count).astype(np.int64)
    obs_t = obs[traj_idx, t_idx]
    action_t = action[traj_idx, t_idx]
    obs_tp1 = obs[traj_idx, t_idx + 1]
    return obs_t, action_t, obs_tp1


def save_checkpoint(
    checkpoint_path: pathlib.Path,
    graphdef: nnx.GraphDef[tuple[WorldModel, nnx.Optimizer]],
    train_state: nnx.State,
    stats: NormalizationStats,
    config: Config,
    epoch: int,
    train_loss: float,
    val_loss: float,
):
    model, _ = nnx.merge(graphdef, train_state)
    payload = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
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


def main(config: Config):
    if config.min_delay <= 0:
        raise ValueError(f"min_delay must be > 0, got {config.min_delay}")
    if config.max_delay <= 0:
        raise ValueError(f"max_delay must be > 0, got {config.max_delay}")
    if config.min_delay > config.max_delay:
        raise ValueError(
            f"Require min_delay <= max_delay, got "
            f"{config.min_delay} > {config.max_delay}"
        )

    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    obs, action, done = load_trajectories(config)
    num_traj, num_steps, obs_dim = obs.shape
    action_dim = action.shape[-1]
    print(f"Loaded trajectories: {num_traj:,}")
    print(f"steps_per_traj={num_steps}, obs_dim={obs_dim}, action_dim={action_dim}")

    valid_rollout_idx, rollout_start_count = build_valid_start_indices(done, config.max_delay)
    train_idx, val_idx = split_indices(valid_rollout_idx, config.val_ratio, config.seed)
    train_idx = maybe_subsample(train_idx, config.max_train_samples, config.seed + 1)
    val_idx = maybe_subsample(val_idx, config.max_val_samples, config.seed + 2)
    print(f"Train rollout samples: {train_idx.shape[0]:,}")
    print(f"Val rollout samples: {val_idx.shape[0]:,}")

    valid_one_step_idx, one_step_start_count = build_valid_start_indices(done, 1)
    stats_obs, stats_action, stats_next_obs = gather_one_step_samples(
        obs=obs,
        action=action,
        flat_idx=valid_one_step_idx,
        start_count=one_step_start_count,
        max_samples=config.max_stats_samples,
        seed=config.seed + 3,
    )
    stats = compute_normalization_stats(stats_obs, stats_action, stats_next_obs)
    with (output_dir / "normalization_stats.pkl").open("wb") as f:
        pickle.dump(stats, f)

    obs_mean = jnp.asarray(stats.obs_mean)
    obs_std = jnp.asarray(stats.obs_std)
    action_mean = jnp.asarray(stats.action_mean)
    action_std = jnp.asarray(stats.action_std)
    delay_feature_dim = get_delay_feature_dim(config.delay_embed_dim)
    print(
        f"Delay config: range=[{config.min_delay}, {config.max_delay}], "
        f"encoding=sincos, feature_dim={delay_feature_dim}"
    )

    rng = jax.random.key(config.seed)
    rng, init_key = jax.random.split(rng)
    model = WorldModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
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
        delay_idx_batch: jax.Array,
    ) -> tuple[nnx.State, dict[str, jax.Array]]:
        model_obj, optimizer_obj = nnx.merge(graphdef, train_state)

        def loss_fn(world_model: WorldModel):
            # delay d in [min_delay, max_delay]
            delay_feat = build_delay_features(
                delay_idx_batch,
                delay_embed_dim=config.delay_embed_dim,
                delay_max_period=config.delay_max_period,
            )

            # New skip target:
            # input (o_t, a_{t+d-1}, d) -> predict o_{t+d}
            #
            idx = delay_idx_batch - 1  # [B], d>=1
            gather_idx = idx[:, None, None]  # [B, 1, 1]
            action_last = jnp.take_along_axis(action_seq_batch, gather_idx, axis=1).squeeze(axis=1)  # [B, A]
            target_from_seq = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)  # [B, D]
            target_obs = target_from_seq

            # Normalize inputs and target
            obs_n = (obs_batch - obs_mean) / obs_std
            action_n = (action_last - action_mean) / action_std
            target_n = (target_obs - obs_mean) / obs_std

            pred_target_n = world_model(obs_n, action_n, delay_feat)
            return jnp.mean(jnp.square(pred_target_n - target_n))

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
        delay_idx_batch: jax.Array,
    ) -> dict[str, jax.Array]:
        model_obj, _ = nnx.merge(graphdef, train_state)
        delay_feat = build_delay_features(
            delay_idx_batch,
            delay_embed_dim=config.delay_embed_dim,
            delay_max_period=config.delay_max_period,
        )

        idx = delay_idx_batch - 1  # [B], d>=1
        gather_idx = idx[:, None, None]
        action_last = jnp.take_along_axis(action_seq_batch, gather_idx, axis=1).squeeze(axis=1)  # [B, A]
        target_from_seq = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)  # [B, D]
        target_obs = target_from_seq

        obs_n = (obs_batch - obs_mean) / obs_std
        action_n = (action_last - action_mean) / action_std
        target_n = (target_obs - obs_mean) / obs_std
        pred_target_n = model_obj(obs_n, action_n, delay_feat)
        mse = jnp.mean(jnp.square(pred_target_n - target_n))
        return {"rollout_mse": mse}

    def gather_rollout_batch(flat_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        traj_idx = (flat_idx // rollout_start_count).astype(np.int64)
        t_idx = (flat_idx % rollout_start_count).astype(np.int64)
        offsets = np.arange(config.max_delay, dtype=np.int64)[None, :]
        obs_batch = obs[traj_idx, t_idx]  # [B, D]
        action_seq_batch = action[traj_idx[:, None], t_idx[:, None] + offsets]  # [B, K, A]
        target_obs_seq_batch = obs[traj_idx[:, None], t_idx[:, None] + offsets + 1]  # [B, K, D]
        return obs_batch, action_seq_batch, target_obs_seq_batch

    metrics_path = output_dir / "metrics.jsonl"
    best_val = float("inf")
    num_train = train_idx.shape[0]
    num_val = val_idx.shape[0]

    for epoch in tqdm.tqdm(range(config.num_epochs), dynamic_ncols=True):
        perm = np.random.default_rng(config.seed + 10_000 + epoch).permutation(num_train)
        train_losses = []
        grad_norms = []
        sampled_delays = []

        for start in range(0, num_train, config.batch_size):
            idx = train_idx[perm[start : start + config.batch_size]]
            obs_batch_np, action_seq_batch_np, target_obs_seq_batch_np = gather_rollout_batch(idx)
            # delay d in [min_delay, max_delay]
            delays_np = np.random.default_rng(config.seed + 20_000 + epoch + start).integers(
                config.min_delay, config.max_delay + 1, size=obs_batch_np.shape[0]
            )

            train_state, info = train_step(
                train_state=train_state,
                obs_batch=jnp.asarray(obs_batch_np),
                action_seq_batch=jnp.asarray(action_seq_batch_np),
                target_obs_seq_batch=jnp.asarray(target_obs_seq_batch_np),
                delay_idx_batch=jnp.asarray(delays_np),
            )
            train_losses.append(float(info["loss"]))
            grad_norms.append(float(info["grad_norm"]))
            sampled_delays.append(float(np.mean(delays_np)))

        val_rollout_mse = []
        val_delays = []
        for start in range(0, num_val, config.val_batch_size):
            idx = val_idx[start : min(start + config.val_batch_size, num_val)]
            obs_batch_np, action_seq_batch_np, target_obs_seq_batch_np = gather_rollout_batch(idx)
            # Fixed seed w.r.t. epoch so val delay mix is comparable across epochs (no epoch-dependent resampling).
            delays_np = np.random.default_rng(config.seed + 30_000 + start).integers(
                config.min_delay, config.max_delay + 1, size=obs_batch_np.shape[0]
            )
            info = eval_step(
                train_state=train_state,
                obs_batch=jnp.asarray(obs_batch_np),
                action_seq_batch=jnp.asarray(action_seq_batch_np),
                target_obs_seq_batch=jnp.asarray(target_obs_seq_batch_np),
                delay_idx_batch=jnp.asarray(delays_np),
            )
            val_rollout_mse.append(float(info["rollout_mse"]))
            val_delays.append(float(np.mean(delays_np)))

        epoch_train_loss = float(np.mean(train_losses))
        epoch_grad_norm = float(np.mean(grad_norms))
        epoch_val_rollout_mse = float(np.mean(val_rollout_mse))
        log = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "train_grad_norm": epoch_grad_norm,
            "train_mean_delay": float(np.mean(sampled_delays)),
            "val_rollout_mse": epoch_val_rollout_mse,
            "val_mean_delay": float(np.mean(val_delays)),
        }
        print(json.dumps(log))
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log) + "\n")

        if epoch_val_rollout_mse < best_val:
            best_val = epoch_val_rollout_mse
            save_checkpoint(
                output_dir / "checkpoints" / "best.pkl",
                graphdef,
                train_state,
                stats,
                config,
                epoch,
                epoch_train_loss,
                epoch_val_rollout_mse,
            )

        if (epoch + 1) % config.checkpoint_interval == 0 or epoch == config.num_epochs - 1:
            save_checkpoint(
                output_dir / "checkpoints" / f"epoch_{epoch:04d}.pkl",
                graphdef,
                train_state,
                stats,
                config,
                epoch,
                epoch_train_loss,
                epoch_val_rollout_mse,
            )

    save_checkpoint(
        output_dir / "checkpoints" / "last.pkl",
        graphdef,
        train_state,
        stats,
        config,
        config.num_epochs - 1,
        epoch_train_loss,
        epoch_val_rollout_mse,
    )
    print("Training finished.")
    print(f"Best validation loss: {best_val:.6f}")
    print(f"Checkpoints saved to: {output_dir / 'checkpoints'}")


if __name__ == "__main__":
    tyro.cli(main)
