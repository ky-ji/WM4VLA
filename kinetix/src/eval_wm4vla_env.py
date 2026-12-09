"""
WM4VLA evaluation under the same outer protocol as `src/eval_flow.py`.

Example:
CUDA_VISIBLE_DEVICES=4 uv run src/eval_wm4vla_env.py \
  --run-path ./outputs/train/logs-bc-wm-random-delay-ft/chunk16_d0_12 \
  --wm-checkpoint-path ./outputs/train/action_sequence_temporal_mlp/checkpoints/best.pkl \
  --config.model.action-chunk-size 16 \
  --output-dir ./outputs/eval/action_sequence_temporal_mlp_wm4vla+_chunk16_d0_12_epoch31_sweep \
  --config.step 31
"""

import collections
import dataclasses
import functools
import math
import pathlib
import pickle
from typing import Any, Literal, Sequence

import flax.nnx as nnx
import jax
from jax.experimental import shard_map
import jax.numpy as jnp
import kinetix.environment.env as kenv
import kinetix.environment.env_state as kenv_state
import kinetix.environment.wrappers as wrappers
import kinetix.render.renderer_pixels as renderer_pixels
import pandas as pd
import tyro

import compute_robot_indices
import mlp_action_sequence_env_progressive_curriculum as wm_runtime
import model as _model
import train_expert


ExecuteHorizonMode = Literal["sweep", "fixed", "delay"]


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    step: int = -1
    num_evals: int = 2048
    num_flow_steps: int = 5

    wm_latency: int = 4
    policy_latency: int = 0
    min_policy_latency: int = 0
    max_policy_latency: int | None = None
    execute_horizon: int = 1
    max_execute_horizon: int = 8
    execute_horizon_mode: ExecuteHorizonMode = "sweep"

    model: _model.ModelConfig = _model.ModelConfig()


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


def _ensure_array(x: Any) -> jax.Array:
    return jnp.asarray(x, dtype=jnp.float32)


def get_total_latency(config: EvalConfig) -> int:
    return config.wm_latency + config.policy_latency


def _execute_horizons_for_policy_latency(config: EvalConfig, policy_latency: int, chunk_size: int) -> range:
    min_execute_horizon = max(1, policy_latency)
    max_execute_horizon = min(chunk_size - policy_latency, config.max_execute_horizon)
    if config.execute_horizon_mode == "sweep":
        return range(min_execute_horizon, max_execute_horizon + 1)
    if config.execute_horizon_mode == "delay":
        return range(min_execute_horizon, min_execute_horizon + 1)
    if config.execute_horizon_mode == "fixed":
        if not (min_execute_horizon <= config.execute_horizon <= max_execute_horizon):
            raise ValueError(
                f"execute_horizon must be in [{min_execute_horizon}, {max_execute_horizon}] for "
                f"policy_latency={policy_latency}, action_chunk_size={chunk_size}; got {config.execute_horizon}"
            )
        return range(config.execute_horizon, config.execute_horizon + 1)
    raise ValueError(f"Unknown execute_horizon_mode: {config.execute_horizon_mode}")


def load_wm_checkpoint(path: str) -> tuple[dict[str, Any], wm_runtime.NormalizationStats, dict[str, Any]]:
    with pathlib.Path(path).open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected checkpoint payload: {type(payload)}")
    if "model_state_dict" not in payload:
        raise KeyError(f"{path} does not contain `model_state_dict`")

    stats_obj = payload.get("normalization_stats")
    if stats_obj is None:
        raise KeyError(f"{path} does not contain `normalization_stats`")
    stats_dict = _dict_like(stats_obj)
    stats = wm_runtime.NormalizationStats(
        obs_mean=stats_dict["obs_mean"],
        obs_std=stats_dict["obs_std"],
        action_mean=stats_dict["action_mean"],
        action_std=stats_dict["action_std"],
    )

    config_obj = payload.get("config", {})
    config = _dict_like(config_obj)
    return payload["model_state_dict"], stats, config


def simulate_prefix(
    env: Any,
    rng: jax.Array,
    obs: jax.Array,
    env_state: Any,
    action_prefix: jax.Array,
    env_params: kenv_state.EnvParams,
) -> tuple[jax.Array, Any]:
    if action_prefix.shape[1] == 0:
        return obs, env_state

    def step(carry, action):
        rng, obs, env_state = carry
        rng, key = jax.random.split(rng)
        next_obs, next_env_state, *_ = env.step(key, env_state, action, env_params)
        return (rng, next_obs, next_env_state), None

    (rng, next_obs, next_env_state), _ = jax.lax.scan(
        step,
        (rng, obs, env_state),
        action_prefix.transpose(1, 0, 2),
    )
    return next_obs, next_env_state


def build_wm4vla_policy_obs(
    obs: jax.Array,
    obs_future_sim: jax.Array,
    action_chunk: jax.Array,
    total_latency: int,
    robot_mask: jax.Array,
    world_model: wm_runtime.PrefixActionMLP,
    wm_stats: wm_runtime.NormalizationStats,
    wm_max_delay: int,
    delay_normalization_max: int,
) -> jax.Array:
    wm_delay_idx = min(max(total_latency, 0), wm_max_delay)
    if wm_delay_idx == 0:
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
        delay_idx = jnp.full((obs.shape[0],), wm_delay_idx, dtype=jnp.int32)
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


def eval(
    config: EvalConfig,
    env: kenv.environment.Environment,
    rng: jax.Array,
    level: kenv_state.EnvState,
    policy: _model.FlowPolicy,
    env_params: kenv_state.EnvParams,
    static_env_params: kenv_state.StaticEnvParams,
    world_model: wm_runtime.PrefixActionMLP,
    wm_stats: wm_runtime.NormalizationStats,
    wm_max_delay: int,
    delay_normalization_max: int,
    robot_mask: jax.Array,
):
    env = train_expert.BatchEnvWrapper(
        wrappers.LogWrapper(wrappers.AutoReplayWrapper(train_expert.NoisyActionWrapper(env))),
        config.num_evals,
    )
    render_video = train_expert.make_render_video(renderer_pixels.make_render_pixels(env_params, static_env_params))
    total_latency = get_total_latency(config)
    chunk_size = policy.action_chunk_size
    assert config.wm_latency >= 0, f"{config.wm_latency=}"
    assert config.policy_latency >= 0, f"{config.policy_latency=}"
    assert config.execute_horizon > 0, f"{config.execute_horizon=}"
    assert config.execute_horizon <= chunk_size, f"{config.execute_horizon=} {chunk_size=}"
    assert config.execute_horizon >= config.policy_latency, f"{config.execute_horizon=} {config.policy_latency=}"
    assert total_latency <= wm_max_delay, f"{total_latency=} {wm_max_delay=}"

    def env_step(carry, action):
        rng, obs, env_state, obs_history, action_history = carry
        rng, key = jax.random.split(rng)
        next_obs, next_env_state, reward, done, info = env.step(key, env_state, action, env_params)
        obs_history = push_history(obs_history, next_obs)
        action_history = push_history(action_history, action)
        return (rng, next_obs, next_env_state, obs_history, action_history), (done, env_state, info)

    def push_history(history: jax.Array, value: jax.Array) -> jax.Array:
        if history.shape[0] == 0:
            return history
        return jnp.concatenate([history[1:], value[None, ...]], axis=0)

    def build_policy_obs(
        obs: jax.Array,
        env_state: Any,
        action_chunk: jax.Array,
        obs_history: jax.Array,
        action_history: jax.Array,
        steps_elapsed: int,
        rng: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        old_prefix = action_chunk[:, : config.policy_latency]
        next_rng, sim_rng = jax.random.split(rng)
        obs_future_sim, _ = simulate_prefix(
            env,
            sim_rng,
            obs,
            env_state,
            old_prefix,
            env_params,
        )

        def use_future_obs(_):
            # Warm-up fallback before we have enough executed history to anchor the WM start state at t - wm_latency.
            return obs_future_sim

        def use_wm_obs(_):
            if config.wm_latency == 0:
                wm_obs = obs
                executed_prefix = jnp.zeros((obs.shape[0], 0, policy.action_dim), dtype=action_chunk.dtype)
            else:
                wm_obs = obs_history[-(config.wm_latency + 1)]
                executed_prefix = action_history[-config.wm_latency :].transpose(1, 0, 2)
            wm_action_prefix = jnp.concatenate([executed_prefix, old_prefix], axis=1)
            return build_wm4vla_policy_obs(
                obs=wm_obs,
                obs_future_sim=obs_future_sim,
                action_chunk=wm_action_prefix,
                total_latency=total_latency,
                robot_mask=robot_mask,
                world_model=world_model,
                wm_stats=wm_stats,
                wm_max_delay=wm_max_delay,
                delay_normalization_max=delay_normalization_max,
            )

        policy_obs = jax.lax.cond(steps_elapsed < config.wm_latency, use_future_obs, use_wm_obs, operand=None)
        return policy_obs, next_rng

    def execute_chunk(carry, _):
        rng, obs, env_state, action_chunk, steps_elapsed, obs_history, action_history = carry
        policy_obs, rng = build_policy_obs(obs, env_state, action_chunk, obs_history, action_history, steps_elapsed, rng)
        rng, key = jax.random.split(rng)
        future_action_chunk = policy.action(key, policy_obs, config.num_flow_steps)
        shift = config.execute_horizon - config.policy_latency
        action_chunk_to_execute = jnp.concatenate(
            [
                action_chunk[:, : config.policy_latency],
                future_action_chunk[:, :shift],
            ],
            axis=1,
        )
        next_action_chunk = jnp.concatenate(
            [
                future_action_chunk[:, shift:],
                jnp.zeros((obs.shape[0], shift, policy.action_dim), dtype=future_action_chunk.dtype),
            ],
            axis=1,
        )
        (rng, next_obs, next_env_state, obs_history, action_history), (dones, env_states, infos) = jax.lax.scan(
            env_step,
            (rng, obs, env_state, obs_history, action_history),
            action_chunk_to_execute.transpose(1, 0, 2),
        )
        return (
            rng,
            next_obs,
            next_env_state,
            next_action_chunk,
            steps_elapsed + config.execute_horizon,
            obs_history,
            action_history,
        ), (dones, env_states, infos)

    rng, key = jax.random.split(rng)
    obs, env_state = env.reset_to_level(key, level, env_params)
    obs_history = jnp.repeat(obs[None, ...], total_latency + 1, axis=0)
    rng, key = jax.random.split(rng)
    action_chunk = policy.action(key, obs, config.num_flow_steps)
    # The action history stores only actions that were actually executed in the environment.
    action_history = jnp.zeros((total_latency, obs.shape[0], policy.action_dim), dtype=action_chunk.dtype)
    scan_length = math.ceil(env_params.max_timesteps / config.execute_horizon)
    _, (dones, env_states, infos) = jax.lax.scan(
        execute_chunk,
        (
            rng,
            obs,
            env_state,
            action_chunk,
            jnp.asarray(0, dtype=jnp.int32),
            obs_history,
            action_history,
        ),
        None,
        length=scan_length,
    )
    dones, env_states, infos = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (dones, env_states, infos))
    assert dones.shape[0] >= env_params.max_timesteps, f"{dones.shape=}"
    return_info = {}
    for key in ["returned_episode_returns", "returned_episode_lengths", "returned_episode_solved"]:
        first_done_idx = jnp.argmax(dones, axis=0)
        return_info[key] = infos[key][first_done_idx, jnp.arange(config.num_evals)].mean()
    video = render_video(jax.tree.map(lambda x: x[:, 0], env_states))
    return return_info, video


def main(
    run_path: str,
    wm_checkpoint_path: str,
    config: EvalConfig = EvalConfig(),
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
    ),
    seed: int = 0,
    output_dir: str | None = "eval_output/wm4vla",
):
    static_env_params = kenv_state.StaticEnvParams(**train_expert.LARGE_ENV_PARAMS, frame_skip=train_expert.FRAME_SKIP)
    env_params = kenv_state.EnvParams()
    levels = train_expert.load_levels(level_paths, static_env_params, env_params)
    static_env_params = static_env_params.replace(screen_dim=train_expert.SCREEN_DIM)

    env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=static_env_params)
    wm_state_dict, wm_stats, wm_config = load_wm_checkpoint(wm_checkpoint_path)
    wm_max_delay = int(_get_field(wm_config, "max_delay", _get_field(wm_config, "max_rollout_steps", 0)))
    if wm_max_delay <= 0:
        raise ValueError(f"Could not infer a positive WM horizon from {wm_checkpoint_path}")
    delay_normalization_max = int(_get_field(wm_config, "delay_normalization_max", wm_max_delay))
    delay_feature_dim = wm_runtime.get_delay_feature_dim()

    state_dicts = []
    for level_path in level_paths:
        level_name = level_path.replace("/", "_").replace(".json", "")
        log_dirs = list(filter(lambda p: p.is_dir() and p.name.isdigit(), pathlib.Path(run_path).iterdir()))
        log_dirs = sorted(log_dirs, key=lambda p: int(p.name))
        with (log_dirs[config.step] / "policies" / f"{level_name}.pkl").open("rb") as f:
            state_dicts.append(pickle.load(f))
    state_dicts = jax.device_put(jax.tree.map(lambda *x: jnp.array(x), *state_dicts))

    obs_dim = jax.eval_shape(env.reset_to_level, jax.random.key(0), jax.tree.map(lambda x: x[0], levels), env_params)[
        0
    ].shape[-1]
    action_dim = env.action_space(env_params).shape[0]

    world_model = wm_runtime.PrefixActionMLP(
        obs_dim=obs_dim,
        action_dim=action_dim,
        horizon=wm_max_delay,
        hidden_dim=int(_get_field(wm_config, "hidden_dim", 512)),
        num_layers=int(_get_field(wm_config, "num_layers", 4)),
        delay_feature_dim=delay_feature_dim,
        rngs=nnx.Rngs(0),
    )
    wm_graphdef, wm_state = nnx.split(world_model)
    wm_state.replace_by_pure_dict(wm_state_dict)
    world_model = nnx.merge(wm_graphdef, wm_state)

    robot_masks = jnp.stack(
        [jnp.asarray(compute_robot_indices.compute_robot_mask(level_path, obs_dim)) for level_path in level_paths],
        axis=0,
    )
    if robot_masks.shape[1] != obs_dim:
        raise ValueError(f"{robot_masks.shape[1]=} does not match {obs_dim=}")

    mesh = jax.make_mesh((jax.local_device_count(),), ("x",))
    pspec = jax.sharding.PartitionSpec("x")
    sharding = jax.sharding.NamedSharding(mesh, pspec)

    @functools.partial(jax.jit, static_argnums=(0,), in_shardings=sharding, out_shardings=sharding)
    @functools.partial(
        shard_map.shard_map,
        mesh=mesh,
        in_specs=(None, pspec, pspec, pspec, pspec),
        out_specs=pspec,
        check_rep=False,
    )
    @functools.partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def _eval(config: EvalConfig, rng: jax.Array, level: kenv_state.EnvState, state_dict, robot_mask):
        policy = _model.FlowPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=config.model,
            rngs=nnx.Rngs(rng),
        )
        graphdef, state = nnx.split(policy)
        state.replace_by_pure_dict(state_dict)
        policy = nnx.merge(graphdef, state)
        eval_info, _ = eval(
            config,
            env,
            rng,
            level,
            policy,
            env_params,
            static_env_params,
            world_model,
            wm_stats,
            wm_max_delay,
            delay_normalization_max,
            robot_mask,
        )
        return eval_info

    rngs = jax.random.split(jax.random.key(seed), len(level_paths))
    results = collections.defaultdict(list)
    chunk_size = config.model.action_chunk_size
    if config.max_execute_horizon <= 0:
        raise ValueError(f"max_execute_horizon must be > 0, got {config.max_execute_horizon}")
    max_valid_policy_latency = min(chunk_size // 2, config.max_execute_horizon)
    max_policy_latency = max_valid_policy_latency if config.max_policy_latency is None else config.max_policy_latency
    if not (0 <= max_policy_latency <= max_valid_policy_latency):
        raise ValueError(
            f"max_policy_latency must be in [0, {max_valid_policy_latency}] for "
            f"action_chunk_size={chunk_size}, got {max_policy_latency}"
        )
    if not (0 <= config.min_policy_latency <= max_policy_latency):
        raise ValueError(
            f"min_policy_latency must be in [0, {max_policy_latency}], got {config.min_policy_latency}"
        )
    for wm_latency in [1, 2, 3, 4]:
        for policy_latency in range(config.min_policy_latency, max_policy_latency + 1):
            total_latency = wm_latency + policy_latency
            if total_latency > wm_max_delay:
                continue
            for execute_horizon in _execute_horizons_for_policy_latency(config, policy_latency, chunk_size):
                print(
                    f"wm_latency={wm_latency} "
                    f"policy_latency={policy_latency} "
                    f"total_latency={total_latency} "
                    f"execute_horizon={execute_horizon}"
                )
                c = dataclasses.replace(
                    config,
                    wm_latency=wm_latency,
                    policy_latency=policy_latency,
                    execute_horizon=execute_horizon,
                )
                out = jax.device_get(_eval(c, rngs, levels, state_dicts, robot_masks))
                mean_returns = float(jnp.mean(out["returned_episode_returns"]))
                mean_lengths = float(jnp.mean(out["returned_episode_lengths"]))
                mean_solved = float(jnp.mean(out["returned_episode_solved"]))
                print(
                    "results "
                    f"wm_latency={wm_latency} "
                    f"policy_latency={policy_latency} "
                    f"execute_horizon={execute_horizon} "
                    f"returned_episode_returns={mean_returns:.4f} "
                    f"returned_episode_lengths={mean_lengths:.4f} "
                    f"returned_episode_solved={mean_solved:.4f}"
                )
                for i in range(len(level_paths)):
                    for k, v in out.items():
                        results[k].append(v[i])
                    # Keep the legacy `delay` column for cross-method plots; it now means policy latency.
                    results["delay"].append(policy_latency)
                    results["method"].append("wm4vla")
                    results["level"].append(level_paths[i])
                    results["execute_horizon"].append(execute_horizon)
                    results["wm_latency"].append(wm_latency)
                    results["policy_latency"].append(policy_latency)
                    results["total_latency"].append(total_latency)

    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(pathlib.Path(output_dir) / "results.csv", index=False)


if __name__ == "__main__":
    tyro.cli(main)
