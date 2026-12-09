"""
完整动作前缀 + MLP world model 训练脚本（env-only loss + progressive curriculum）。

课程方式：
  d in [1, 2] -> [1, 3] -> ... -> [1, max_delay]

默认会把总 epoch 尽量平均分配到每个 stage；也可以用 `curriculum_stage_epochs`
手动指定每个 stage 持续多少个 epoch。

示例：
  CUDA_VISIBLE_DEVICES=3 uv run src/mlp_action_sequence_env_progressive_curriculum.py \
    --config.run-path ./expert \
    --config.output-dir ./outputs/train/mlp_action_sequence_env_progressive_curriculum \
    --config.num-epochs 49 \
    --config.batch-size 4096 \
    --config.min-delay 1 \
    --config.max-delay 8 \
    --config.curriculum-start-max-delay 2
    
CUDA_VISIBLE_DEVICES=0 uv run src/mlp_action_sequence_env_progressive_curriculum.py \
    --config.run-path ./expert \
    --config.output-dir ./outputs/train/action_sequence_temporal_mlp \
    --config.num-epochs 55 \
    --config.batch-size 4096 \
    --config.min-delay 1 \
    --config.max-delay 12 \
    --config.curriculum-start-max-delay 2 \
    --config.curriculum-step 1 \
    --config.curriculum-stage-epochs 5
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
    run_path: str
    level_paths: Sequence[str] = DEFAULT_LEVEL_PATHS
    output_dir: str = "wm-output/mlp_action_sequence_env_progressive_curriculum/default"
    seed: int = 0
    num_epochs: int = 55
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
    max_delay: int = 12
    delay_normalization_max: int | None = None
    max_stats_samples: int = 1_000_000
    curriculum_start_max_delay: int = 2
    curriculum_step: int = 1
    # 0 means auto: distribute num_epochs as evenly as possible across stages.
    curriculum_stage_epochs: int = 5


@dataclasses.dataclass(frozen=True)
class NormalizationStats:
    obs_mean: np.ndarray
    obs_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray


class Mlp(nnx.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        rngs: nnx.Rngs,
    ):
        self.fc1 = nnx.Linear(in_features, hidden_features, use_bias=use_bias, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_features, out_features, use_bias=use_bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.fc1(x)
        x = nnx.gelu(x)
        x = self.fc2(x)
        return x


class ActionMLPTemporalMixerBlock(nnx.Module):
    def __init__(self, num_slots: int, hidden_dim: int, *, rngs: nnx.Rngs):
        token_hidden_dim = max(num_slots * 2, 16)
        self.token_norm = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.token_mix_in = nnx.Linear(num_slots, token_hidden_dim, use_bias=False, rngs=rngs)
        self.token_mix_out = nnx.Linear(token_hidden_dim, num_slots, use_bias=False, rngs=rngs)
        self.channel_norm = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.channel_mix = Mlp(
            in_features=hidden_dim,
            hidden_features=hidden_dim * 4,
            out_features=hidden_dim,
            rngs=rngs,
        )

    def __call__(self, slot_features: jax.Array, valid_mask: jax.Array) -> jax.Array:
        slot_mask = valid_mask[..., None].astype(slot_features.dtype)

        token_mixed = self.token_norm(slot_features) * slot_mask
        token_mixed = jnp.swapaxes(token_mixed, 1, 2)
        token_mixed = self.token_mix_in(token_mixed)
        token_mixed = nnx.gelu(token_mixed)
        token_mixed = self.token_mix_out(token_mixed)
        token_mixed = jnp.swapaxes(token_mixed, 1, 2) * slot_mask
        slot_features = slot_features + token_mixed

        channel_mixed = self.channel_norm(slot_features)
        channel_mixed = self.channel_mix(channel_mixed) * slot_mask
        slot_features = slot_features + channel_mixed
        return slot_features * slot_mask


class ActionPrefixEncoder(nnx.Module):
    def __init__(self, action_dim: int, horizon: int, model_hidden_dim: int, *, rngs: nnx.Rngs):
        if horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {horizon}")
        self.action_dim = action_dim
        self.num_slots = horizon
        self.slot_dim = action_dim + 1
        self.hidden_dim = max(model_hidden_dim // 4, 128)
        self.slot_embedder = Mlp(
            in_features=self.slot_dim,
            hidden_features=model_hidden_dim * 2,
            out_features=self.hidden_dim,
            rngs=rngs,
        )
        self.position_embedding = nnx.Param(
            jax.random.normal(rngs.params(), (1, self.num_slots, self.hidden_dim), dtype=jnp.float32) * 0.02
        )
        self.temporal_mixer = [
            ActionMLPTemporalMixerBlock(
                num_slots=self.num_slots,
                hidden_dim=self.hidden_dim,
                rngs=rngs,
            )
            for _ in range(2)
        ]
        self.pool_norm = nnx.LayerNorm(self.hidden_dim, rngs=rngs)
        self.pool_score = nnx.Linear(self.hidden_dim, 1, use_bias=False, rngs=rngs)
        self.summary_norm = nnx.LayerNorm(self.hidden_dim, rngs=rngs)

    def __call__(self, action_seq: jax.Array, action_mask: jax.Array) -> jax.Array:
        if action_seq.ndim != 3:
            raise ValueError(f"Expected action_seq with shape [B, T, A], got {action_seq.shape}")
        if action_seq.shape[-1] != self.action_dim:
            raise ValueError(f"Expected action dim {self.action_dim}, got {action_seq.shape[-1]}")
        if action_mask.ndim != 2:
            raise ValueError(f"Expected action_mask with shape [B, T], got {action_mask.shape}")
        if action_seq.shape[:2] != action_mask.shape:
            raise ValueError(f"Mismatched action_seq/action_mask shapes: {action_seq.shape} vs {action_mask.shape}")
        if action_seq.shape[1] > self.num_slots:
            raise ValueError(f"Expected at most {self.num_slots} slots, got {action_seq.shape[1]}")

        valid_mask = (action_mask > 0).astype(jnp.float32)
        masked_action_seq = action_seq * valid_mask[..., None]
        packed_action = jnp.concatenate([masked_action_seq, valid_mask[..., None]], axis=-1)

        slot_features = self.slot_embedder(packed_action)
        slot_features = slot_features + self.position_embedding.value[:, : action_seq.shape[1], :]

        if action_seq.shape[1] < self.num_slots:
            pad_slots = self.num_slots - action_seq.shape[1]
            slot_features = jnp.pad(slot_features, ((0, 0), (0, pad_slots), (0, 0)))
            valid_mask = jnp.pad(valid_mask, ((0, 0), (0, pad_slots)))

        slot_mask = valid_mask[..., None].astype(slot_features.dtype)
        slot_features = slot_features * slot_mask
        for layer in self.temporal_mixer:
            slot_features = layer(slot_features, valid_mask)

        pool_logits = self.pool_score(self.pool_norm(slot_features)).squeeze(axis=-1)
        pool_logits = jnp.where(valid_mask > 0, pool_logits, jnp.finfo(slot_features.dtype).min)
        pool_weights = jax.nn.softmax(pool_logits, axis=1)[..., None]
        pooled_features = jnp.sum(slot_features * pool_weights, axis=1)
        return self.summary_norm(pooled_features)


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

        self.action_encoder = ActionPrefixEncoder(
            action_dim=action_dim,
            horizon=horizon,
            model_hidden_dim=hidden_dim,
            rngs=rngs,
        )
        self.delay_encoder = Mlp(
            in_features=delay_feature_dim,
            hidden_features=hidden_dim * 4,
            out_features=self.action_encoder.hidden_dim,
            rngs=rngs,
        )
        input_dim = obs_dim + self.action_encoder.hidden_dim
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
        action_summary = self.action_encoder(action_seq, action_mask)
        delay_summary = self.delay_encoder(delay_feat)
        conditioning_summary = action_summary + delay_summary
        x = jnp.concatenate([obs, conditioning_summary], axis=-1)
        x = nnx.silu(self.in_layer(x))
        for layer in self.hidden_layers:
            x = nnx.silu(layer(x))
        return self.out_layer(x)


def build_action_prefix_mask(delay_idx: jax.Array, horizon: int) -> jax.Array:
    positions = jnp.arange(horizon, dtype=delay_idx.dtype)[None, :]
    return (positions < delay_idx[:, None]).astype(jnp.float32)


def get_delay_feature_dim() -> int:
    return 1


def build_delay_features(
    delay_idx: jax.Array,
    *,
    delay_normalization_max: int,
) -> jax.Array:
    if delay_normalization_max <= 0:
        raise ValueError(f"delay_normalization_max must be > 0, got {delay_normalization_max}")
    d = delay_idx.astype(jnp.float32)
    if d.ndim != 1:
        d = d.reshape(-1)
    if delay_normalization_max == 1:
        return jnp.zeros((d.shape[0], 1), dtype=jnp.float32)
    delay_scalar = (d - 1.0) / float(delay_normalization_max - 1)
    return delay_scalar[:, None].astype(jnp.float32)


def save_checkpoint(
    checkpoint_path: pathlib.Path,
    graphdef: nnx.GraphDef[tuple[PrefixActionMLP, nnx.Optimizer]],
    train_state: nnx.State,
    stats: NormalizationStats,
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


def build_stage_max_delays(config: Config) -> list[int]:
    if config.curriculum_step <= 0:
        raise ValueError(f"curriculum_step must be > 0, got {config.curriculum_step}")
    if config.curriculum_start_max_delay < config.min_delay:
        raise ValueError(
            "curriculum_start_max_delay must be >= min_delay, got "
            f"{config.curriculum_start_max_delay} < {config.min_delay}"
        )
    if config.curriculum_start_max_delay > config.max_delay:
        raise ValueError(
            "curriculum_start_max_delay must be <= max_delay, got "
            f"{config.curriculum_start_max_delay} > {config.max_delay}"
        )

    stage_max_delays = list(range(config.curriculum_start_max_delay, config.max_delay + 1, config.curriculum_step))
    if stage_max_delays[-1] != config.max_delay:
        stage_max_delays.append(config.max_delay)
    return stage_max_delays


def resolve_curriculum(
    epoch: int,
    config: Config,
    stage_max_delays: Sequence[int],
) -> tuple[int, int, str, int]:
    if config.curriculum_stage_epochs > 0:
        stage_idx = min(epoch // config.curriculum_stage_epochs, len(stage_max_delays) - 1)
    else:
        num_stages = len(stage_max_delays)
        if config.num_epochs < num_stages:
            raise ValueError(
                f"num_epochs={config.num_epochs} is smaller than num_stages={num_stages}; "
                "increase num_epochs or set curriculum_stage_epochs explicitly."
            )
        base_epochs = config.num_epochs // num_stages
        extra_epochs = config.num_epochs % num_stages
        boundary = 0
        stage_idx = num_stages - 1
        for idx in range(num_stages):
            stage_len = base_epochs + (1 if idx < extra_epochs else 0)
            next_boundary = boundary + stage_len
            if epoch < next_boundary:
                stage_idx = idx
                break
            boundary = next_boundary

    stage_max_delay = stage_max_delays[stage_idx]
    phase_name = f"stage_{stage_idx + 1}_d{config.min_delay}_to_d{stage_max_delay}"
    return config.min_delay, stage_max_delay, phase_name, stage_idx


def main(config: Config):
    if config.min_delay <= 0:
        raise ValueError(f"min_delay must be > 0, got {config.min_delay}")
    if config.max_delay <= 0:
        raise ValueError(f"max_delay must be > 0, got {config.max_delay}")
    if config.min_delay > config.max_delay:
        raise ValueError(f"Require min_delay <= max_delay, got {config.min_delay} > {config.max_delay}")
    if config.curriculum_stage_epochs < 0:
        raise ValueError(f"curriculum_stage_epochs must be >= 0, got {config.curriculum_stage_epochs}")
    if config.delay_normalization_max is not None and config.delay_normalization_max <= 0:
        raise ValueError(
            f"delay_normalization_max must be > 0 when provided, got {config.delay_normalization_max}"
        )

    stage_max_delays = build_stage_max_delays(config)
    delay_normalization_max = config.delay_normalization_max or config.max_delay

    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    obs, action, done, env_mask = load_trajectories_with_env_masks(config)
    num_traj, num_steps, obs_dim = obs.shape
    action_dim = action.shape[-1]
    print(f"Loaded trajectories: {num_traj:,}")
    print(f"steps_per_traj={num_steps}, obs_dim={obs_dim}, action_dim={action_dim}")
    print(f"Curriculum stage max delays: {stage_max_delays}")
    if config.curriculum_stage_epochs > 0:
        print(f"Curriculum schedule: fixed {config.curriculum_stage_epochs} epoch(s) per stage")
    else:
        print("Curriculum schedule: auto-even split across stages")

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
    delay_feature_dim = get_delay_feature_dim()
    print(
        f"Delay config: range=[{config.min_delay}, {config.max_delay}], "
        f"encoding=normalized_scalar, normalization_max={delay_normalization_max}, feature_dim={delay_feature_dim}"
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
            delay_feat = build_delay_features(
                delay_idx_batch,
                delay_normalization_max=delay_normalization_max,
            )
            action_mask = build_action_prefix_mask(delay_idx_batch, config.max_delay)
            gather_idx = (delay_idx_batch - 1)[:, None, None]
            target_obs = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)

            obs_n = (obs_batch - obs_mean) / obs_std
            action_seq_n = (action_seq_batch - action_mean) / action_std
            target_n = (target_obs - obs_mean) / obs_std

            pred_target_n = world_model(obs_n, action_seq_n, action_mask, delay_feat)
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
        delay_feat = build_delay_features(
            delay_idx_batch,
            delay_normalization_max=delay_normalization_max,
        )
        action_mask = build_action_prefix_mask(delay_idx_batch, config.max_delay)
        gather_idx = (delay_idx_batch - 1)[:, None, None]
        target_obs = jnp.take_along_axis(target_obs_seq_batch, gather_idx, axis=1).squeeze(axis=1)

        obs_n = (obs_batch - obs_mean) / obs_std
        action_seq_n = (action_seq_batch - action_mean) / action_std

        pred_target_n = model_obj(obs_n, action_seq_n, action_mask, delay_feat)
        pred_target = pred_target_n * obs_std + obs_mean
        full_mse = jnp.mean(jnp.square(pred_target - target_obs), axis=-1)

        env_mask_f = env_mask_batch.astype(pred_target.dtype)
        env_count = jnp.maximum(jnp.sum(env_mask_f, axis=-1), 1.0)
        env_mse = jnp.sum(jnp.square(pred_target - target_obs) * env_mask_f, axis=-1) / env_count
        return full_mse, env_mse

    def gather_rollout_batch(
        flat_idx: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        epoch_min_delay, epoch_max_delay, phase_name, stage_idx = resolve_curriculum(epoch, config, stage_max_delays)
        perm = np.random.default_rng(config.seed + 10_000 + epoch).permutation(num_train)
        train_losses = []
        grad_norms = []
        sampled_delays = []

        for start in range(0, num_train, config.batch_size):
            idx = train_idx[perm[start : start + config.batch_size]]
            obs_batch_np, action_seq_batch_np, target_obs_seq_batch_np, env_mask_batch_np = gather_rollout_batch(idx)
            delays_np = np.random.default_rng(config.seed + 20_000 + epoch + start).integers(
                epoch_min_delay, epoch_max_delay + 1, size=obs_batch_np.shape[0]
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

        metrics = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_grad_norm": float(np.mean(grad_norms)),
            "train_mean_delay": float(np.mean(sampled_delays)),
            "train_curriculum_stage": stage_idx + 1,
            "train_curriculum_num_stages": len(stage_max_delays),
            "train_curriculum_phase": phase_name,
            "train_curriculum_min_delay": epoch_min_delay,
            "train_curriculum_max_delay": epoch_max_delay,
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
