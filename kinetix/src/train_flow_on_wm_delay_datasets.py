"""Fine-tune a FlowPolicy from BC checkpoints on WM-generated datasets.

Example:
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run src/train_flow_on_wm_delay_datasets.py \
    --config.data-root ./outputs/offline_dataset/random_delay_dataset_chunk16_d0_12 \
    --config.load-dir ./outputs/train/bc_chunk16/lyric-pyramid-1/31 \
    --config.output-dir ./outputs/train/logs-bc-wm-random-delay-ft/chunk16_d0_12 \
    --config.min-delay 0 \
    --config.max-delay 12 \
    --config.num-epochs 32 \
    --config.model.action-chunk-size 16 \
    --config.batch-size 256 \
    --config.learning-rate 1e-4

The output directory is compatible with src/eval_wm4vla_env.py:
uv run src/eval_wm4vla_env.py \
  --run-path ./logs-bc-wm-delay-ft/run0 \
  --wm-checkpoint-path /path/to/wm/checkpoints/best.pkl \
  --output-dir ./eval_output/wm_delay_ft
"""

import dataclasses
import functools
import json
import pathlib
import pickle
from typing import Literal
from typing import Sequence

from flax import struct
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import tyro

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
    data_root: str
    # Directory containing policies/<level_name>.pkl from the original BC checkpoint.
    load_dir: str
    output_dir: str = "logs-bc-wm-delay-ft/run0"
    level_paths: Sequence[str] = DEFAULT_LEVEL_PATHS
    min_delay: int = 0
    max_delay: int | None = 12
    batch_size: int = 512
    num_epochs: int = 5
    batches_per_epoch: int | None = None
    seed: int = 0
    data_format: Literal["auto", "mixed", "per_delay"] = "auto"

    model: _model.ModelConfig = _model.ModelConfig()
    learning_rate: float = 1e-4
    grad_norm_clip: float = 10.0
    weight_decay: float = 1e-2
    lr_warmup_steps: int = 200


@struct.dataclass
class TrainCarry:
    rng: jax.Array
    train_state: nnx.State
    graphdef: nnx.GraphDef[tuple[_model.FlowPolicy, nnx.Optimizer]] = struct.field(pytree_node=False)


def _level_name(level_path: str) -> str:
    return level_path.replace("/", "_").replace(".json", "")


def _discover_delays(data_root: pathlib.Path, min_delay: int, max_delay: int | None) -> list[int]:
    delays = []
    for path in data_root.glob("delay_*"):
        if not path.is_dir():
            continue
        try:
            delays.append(int(path.name.removeprefix("delay_")))
        except ValueError:
            continue
    delays = sorted(d for d in delays if d >= min_delay and (max_delay is None or d <= max_delay))
    if not delays:
        raise FileNotFoundError(f"No delay_* directories found in {data_root}")
    return delays


def _has_mixed_data(data_root: pathlib.Path, level_paths: Sequence[str]) -> bool:
    return all((data_root / "data" / f"{_level_name(level_path)}.npz").exists() for level_path in level_paths)


def _load_mixed_data(
    data_root: pathlib.Path,
    level_paths: Sequence[str],
    min_delay: int,
    max_delay: int | None,
) -> tuple[list[dict[str, np.ndarray]], int, int, int, list[int], list[int]]:
    level_data = []
    obs_dim = action_dim = action_chunk_size = None
    samples_per_level = []
    delay_values: set[int] = set()
    for level_path in level_paths:
        level_name = _level_name(level_path)
        npz_path = data_root / "data" / f"{level_name}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing mixed-delay dataset: {npz_path}")
        with np.load(npz_path) as data:
            obs = data["obs"].astype(np.float32)
            action_chunk = data["action_chunk"].astype(np.float32)
            if "delay" not in data.files:
                raise KeyError(
                    f"{npz_path} does not contain `delay`; regenerate with generate_wm_random_delay_dataset.py"
                )
            delay = data["delay"].astype(np.int32)

        if obs.ndim != 2:
            raise ValueError(f"Expected obs [N, D] in {npz_path}, got {obs.shape}")
        if action_chunk.ndim != 3:
            raise ValueError(f"Expected action_chunk [N, H, A] in {npz_path}, got {action_chunk.shape}")
        if obs.shape[0] != action_chunk.shape[0] or obs.shape[0] != delay.shape[0]:
            raise ValueError(
                f"Mismatched sample counts in {npz_path}: obs={obs.shape[0]}, "
                f"action_chunk={action_chunk.shape[0]}, delay={delay.shape[0]}"
            )

        keep = delay >= min_delay
        if max_delay is not None:
            keep = np.logical_and(keep, delay <= max_delay)
        obs = obs[keep]
        action_chunk = action_chunk[keep]
        delay = delay[keep]
        if obs.shape[0] == 0:
            raise ValueError(f"No samples left in {npz_path} after delay filtering")

        obs_dim = obs.shape[-1] if obs_dim is None else obs_dim
        action_chunk_size = action_chunk.shape[1] if action_chunk_size is None else action_chunk_size
        action_dim = action_chunk.shape[-1] if action_dim is None else action_dim
        if (
            obs.shape[-1] != obs_dim
            or action_chunk.shape[1] != action_chunk_size
            or action_chunk.shape[-1] != action_dim
        ):
            raise ValueError(f"Inconsistent dimensions in {npz_path}")

        level_data.append({"obs": obs, "action_chunk": action_chunk, "delay": delay})
        samples_per_level.append(obs.shape[0])
        delay_values.update(int(x) for x in np.unique(delay))
        print(f"Loaded mixed-delay {level_name}: {obs.shape[0]:,} samples")

    assert obs_dim is not None and action_dim is not None and action_chunk_size is not None
    return level_data, obs_dim, action_dim, action_chunk_size, samples_per_level, sorted(delay_values)


def _load_delay_data(
    data_root: pathlib.Path,
    delays: Sequence[int],
    level_paths: Sequence[str],
) -> tuple[dict[int, list[dict[str, np.ndarray]]], int, int, int]:
    data_by_delay: dict[int, list[dict[str, np.ndarray]]] = {}
    obs_dim = action_dim = action_chunk_size = None
    for delay in delays:
        level_data = []
        for level_path in level_paths:
            level_name = _level_name(level_path)
            npz_path = data_root / f"delay_{delay:02d}" / "data" / f"{level_name}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing generated dataset: {npz_path}")
            with np.load(npz_path) as data:
                obs = data["obs"].astype(np.float32)
                action_chunk = data["action_chunk"].astype(np.float32)
            if obs.ndim != 2:
                raise ValueError(f"Expected obs [N, D] in {npz_path}, got {obs.shape}")
            if action_chunk.ndim != 3:
                raise ValueError(f"Expected action_chunk [N, H, A] in {npz_path}, got {action_chunk.shape}")
            if obs.shape[0] != action_chunk.shape[0]:
                raise ValueError(f"Mismatched sample counts in {npz_path}: {obs.shape[0]} vs {action_chunk.shape[0]}")
            if obs.shape[0] == 0:
                raise ValueError(f"No samples in {npz_path}")
            obs_dim = obs.shape[-1] if obs_dim is None else obs_dim
            action_chunk_size = action_chunk.shape[1] if action_chunk_size is None else action_chunk_size
            action_dim = action_chunk.shape[-1] if action_dim is None else action_dim
            if (
                obs.shape[-1] != obs_dim
                or action_chunk.shape[1] != action_chunk_size
                or action_chunk.shape[-1] != action_dim
            ):
                raise ValueError(f"Inconsistent dimensions in {npz_path}")
            level_data.append({"obs": obs, "action_chunk": action_chunk})
            print(f"Loaded delay={delay} {level_name}: {obs.shape[0]:,} samples")
        data_by_delay[delay] = level_data
    assert obs_dim is not None and action_dim is not None and action_chunk_size is not None
    return data_by_delay, obs_dim, action_dim, action_chunk_size


def _sample_per_delay_batch(
    data_by_delay: dict[int, list[dict[str, np.ndarray]]],
    delays: Sequence[int],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_levels = len(next(iter(data_by_delay.values())))
    first = next(iter(data_by_delay.values()))[0]
    obs_dim = first["obs"].shape[-1]
    action_chunk_size = first["action_chunk"].shape[1]
    action_dim = first["action_chunk"].shape[-1]

    obs_batch = np.empty((num_levels, batch_size, obs_dim), dtype=np.float32)
    action_chunk_batch = np.empty((num_levels, batch_size, action_chunk_size, action_dim), dtype=np.float32)
    delay_batch = np.empty((num_levels, batch_size), dtype=np.int32)

    delays_arr = np.asarray(delays, dtype=np.int32)
    for level_idx in range(num_levels):
        sampled_delays = rng.choice(delays_arr, size=batch_size, replace=True)
        delay_batch[level_idx] = sampled_delays
        for delay in np.unique(sampled_delays):
            positions = np.nonzero(sampled_delays == delay)[0]
            level_data = data_by_delay[int(delay)][level_idx]
            sample_idxs = rng.integers(0, level_data["obs"].shape[0], size=positions.shape[0])
            obs_batch[level_idx, positions] = level_data["obs"][sample_idxs]
            action_chunk_batch[level_idx, positions] = level_data["action_chunk"][sample_idxs]
    return obs_batch, action_chunk_batch, delay_batch


def _sample_mixed_batch(
    level_data: Sequence[dict[str, np.ndarray]],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_levels = len(level_data)
    obs_dim = level_data[0]["obs"].shape[-1]
    action_chunk_size = level_data[0]["action_chunk"].shape[1]
    action_dim = level_data[0]["action_chunk"].shape[-1]

    obs_batch = np.empty((num_levels, batch_size, obs_dim), dtype=np.float32)
    action_chunk_batch = np.empty((num_levels, batch_size, action_chunk_size, action_dim), dtype=np.float32)
    delay_batch = np.empty((num_levels, batch_size), dtype=np.int32)

    for level_idx, data in enumerate(level_data):
        sample_idxs = rng.integers(0, data["obs"].shape[0], size=batch_size)
        obs_batch[level_idx] = data["obs"][sample_idxs]
        action_chunk_batch[level_idx] = data["action_chunk"][sample_idxs]
        delay_batch[level_idx] = data["delay"][sample_idxs]
    return obs_batch, action_chunk_batch, delay_batch


def _save_policies(
    output_dir: pathlib.Path,
    epoch: int,
    level_paths: Sequence[str],
    carry: TrainCarry,
) -> None:
    policy_dir = output_dir / str(epoch) / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    for level_idx, level_path in enumerate(level_paths):
        level_name = _level_name(level_path)
        level_train_state = jax.tree.map(lambda x: x[level_idx], carry.train_state)
        with (policy_dir / f"{level_name}.pkl").open("wb") as f:
            policy, _ = nnx.merge(carry.graphdef, level_train_state)
            pickle.dump(nnx.state(policy).to_pure_dict(), f)


def main(config: Config) -> None:
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {config.batch_size}")
    if config.num_epochs <= 0:
        raise ValueError(f"num_epochs must be > 0, got {config.num_epochs}")
    if config.min_delay < 0:
        raise ValueError(f"min_delay must be >= 0, got {config.min_delay}")
    if config.max_delay is not None and config.max_delay < config.min_delay:
        raise ValueError(f"max_delay must be >= min_delay, got {config.max_delay} < {config.min_delay}")

    data_root = pathlib.Path(config.data_root)
    output_dir = pathlib.Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.data_format == "auto":
        data_format = "mixed" if _has_mixed_data(data_root, config.level_paths) else "per_delay"
    else:
        data_format = config.data_format

    if data_format == "mixed":
        mixed_data, obs_dim, action_dim, action_chunk_size, samples_per_level, delays = _load_mixed_data(
            data_root,
            config.level_paths,
            config.min_delay,
            config.max_delay,
        )
        data_by_delay = None
    elif data_format == "per_delay":
        delays = _discover_delays(data_root, config.min_delay, config.max_delay)
        data_by_delay, obs_dim, action_dim, action_chunk_size = _load_delay_data(
            data_root,
            delays,
            config.level_paths,
        )
        mixed_data = None
        samples_per_level = [
            sum(data_by_delay[delay][level_idx]["obs"].shape[0] for delay in delays)
            for level_idx in range(len(config.level_paths))
        ]
    else:
        raise ValueError(f"Invalid data_format: {data_format}")

    if action_chunk_size != config.model.action_chunk_size:
        raise ValueError(
            f"Generated action_chunk_size={action_chunk_size} does not match model.action_chunk_size="
            f"{config.model.action_chunk_size}"
        )

    batches_per_epoch = config.batches_per_epoch or max(1, min(samples_per_level) // config.batch_size)
    print(f"Data format: {data_format}")
    print(f"Delays: {delays}")
    print(f"Batches per epoch: {batches_per_epoch}")

    state_dicts = []
    for level_path in config.level_paths:
        level_name = _level_name(level_path)
        policy_path = pathlib.Path(config.load_dir) / "policies" / f"{level_name}.pkl"
        if not policy_path.exists():
            raise FileNotFoundError(f"Missing BC checkpoint policy: {policy_path}")
        with policy_path.open("rb") as f:
            state_dicts.append(pickle.load(f))
    state_dicts = jax.device_put(jax.tree.map(lambda *x: jnp.asarray(x), *state_dicts))

    num_levels = len(config.level_paths)
    mesh = jax.make_mesh((jax.local_device_count(),), ("level",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("level"))

    @functools.partial(jax.jit, in_shardings=(sharding, sharding), out_shardings=sharding)
    @jax.vmap
    def init(rng: jax.Array, state_dict: dict) -> TrainCarry:
        rng, key = jax.random.split(rng)
        policy = _model.FlowPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=config.model,
            rngs=nnx.Rngs(key),
        )
        graphdef, state = nnx.split(policy)
        state.replace_by_pure_dict(state_dict)
        policy = nnx.merge(graphdef, state)
        optimizer = nnx.Optimizer(
            policy,
            optax.chain(
                optax.clip_by_global_norm(config.grad_norm_clip),
                optax.adamw(
                    optax.warmup_constant_schedule(0, config.learning_rate, config.lr_warmup_steps),
                    weight_decay=config.weight_decay,
                ),
            ),
        )
        graphdef, train_state = nnx.split((policy, optimizer))
        return TrainCarry(rng=rng, train_state=train_state, graphdef=graphdef)

    @functools.partial(
        jax.jit,
        donate_argnums=(0,),
        in_shardings=(sharding, sharding, sharding),
        out_shardings=sharding,
    )
    @jax.vmap
    def train_batch(carry: TrainCarry, obs_batch: jax.Array, action_chunk_batch: jax.Array):
        rng, key = jax.random.split(carry.rng)
        policy, optimizer = nnx.merge(carry.graphdef, carry.train_state)

        def loss_fn(policy_obj: _model.FlowPolicy):
            return policy_obj.loss(key, obs_batch, action_chunk_batch)

        loss, grads = nnx.value_and_grad(loss_fn)(policy)
        optimizer.update(grads)
        _, next_train_state = nnx.split((policy, optimizer))
        return TrainCarry(rng=rng, train_state=next_train_state, graphdef=carry.graphdef), {
            "loss": loss,
            "grad_norm": optax.global_norm(grads),
        }

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    rngs = jax.random.split(jax.random.key(config.seed), num_levels)
    carry = init(jax.device_put(rngs, sharding), jax.device_put(state_dicts, sharding))
    np_rng = np.random.default_rng(config.seed)
    metrics_path = output_dir / "metrics.jsonl"

    for epoch in range(config.num_epochs):
        losses = []
        grad_norms = []
        mean_delays = []
        for _ in tqdm.tqdm(range(batches_per_epoch), desc=f"epoch {epoch}", dynamic_ncols=True):
            if data_format == "mixed":
                assert mixed_data is not None
                obs_batch, action_chunk_batch, delay_batch = _sample_mixed_batch(
                    mixed_data,
                    config.batch_size,
                    np_rng,
                )
            else:
                assert data_by_delay is not None
                obs_batch, action_chunk_batch, delay_batch = _sample_per_delay_batch(
                    data_by_delay,
                    delays,
                    config.batch_size,
                    np_rng,
                )
            carry, info = train_batch(
                carry,
                jax.device_put(obs_batch, sharding),
                jax.device_put(action_chunk_batch, sharding),
            )
            info = jax.device_get(info)
            losses.append(float(np.mean(info["loss"])))
            grad_norms.append(float(np.mean(info["grad_norm"])))
            mean_delays.append(float(np.mean(delay_batch)))

        metrics = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "grad_norm": float(np.mean(grad_norms)),
            "mean_sampled_delay": float(np.mean(mean_delays)),
            "batches_per_epoch": batches_per_epoch,
        }
        print(json.dumps(metrics))
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
        _save_policies(output_dir, epoch, config.level_paths, carry)

    print(f"Saved fine-tuned policies to: {output_dir}")


if __name__ == "__main__":
    tyro.cli(main)
