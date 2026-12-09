"""
  CUDA_VISIBLE_DEVICES=0 TMPDIR=/tmp uv run src/eval_flow.py \
    --run-path ./pkl/bc \
    --config.step 31 \
    --config.methods naive realtime \
    --output-dir ./outputs/eval/flow_naive_rtc

  CUDA_VISIBLE_DEVICES=5 TMPDIR=/tmp uv run src/eval_flow.py \
    --run-path ./outputs/train/bc_chunk16/lyric-pyramid-1 \
    --config.step 31 \
    --config.methods naive rtc \
    --config.model.action-chunk-size 16 \
    --config.min-inference-delay 0 \
    --config.max-inference-delay 8 \
    --config.execute-horizon-mode sweep \
    --output-dir ./outputs/eval/flow_chunk16_naive_rtc_delay_0_8_sweep
"""



import collections
import dataclasses
import functools
import math
import pathlib
import pickle
from typing import Literal
from typing import Sequence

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

import model as _model
import train_expert


EvalMethodName = Literal["naive", "navie", "realtime", "rtc", "bid", "hard_masking"]
ExecuteHorizonMode = Literal["sweep", "fixed", "delay"]


@dataclasses.dataclass(frozen=True)
class NaiveMethodConfig:
    pass


@dataclasses.dataclass(frozen=True)
class RealtimeMethodConfig:
    prefix_attention_schedule: _model.PrefixAttentionSchedule = "exp"
    max_guidance_weight: float = 5.0


@dataclasses.dataclass(frozen=True)
class BIDMethodConfig:
    n_samples: int = 16
    bid_k: int | None = None


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    step: int = -1
    weak_step: int | None = None
    num_evals: int = 2048
    num_flow_steps: int = 5

    inference_delay: int = 0
    min_inference_delay: int = 0
    max_inference_delay: int | None = None
    execute_horizon: int = 1
    max_execute_horizon: int = 8
    execute_horizon_mode: ExecuteHorizonMode = "sweep"
    method: NaiveMethodConfig | RealtimeMethodConfig | BIDMethodConfig = NaiveMethodConfig()
    methods: Sequence[EvalMethodName] = ("naive", "realtime", "bid", "hard_masking")

    model: _model.ModelConfig = _model.ModelConfig()


def _canonical_method_name(method_name: EvalMethodName) -> EvalMethodName:
    if method_name == "navie":
        return "naive"
    if method_name == "rtc":
        return "realtime"
    return method_name


def _method_config(method_name: EvalMethodName) -> NaiveMethodConfig | RealtimeMethodConfig | BIDMethodConfig:
    method_name = _canonical_method_name(method_name)
    if method_name == "naive":
        return NaiveMethodConfig()
    if method_name == "realtime":
        return RealtimeMethodConfig()
    if method_name == "bid":
        return BIDMethodConfig()
    if method_name == "hard_masking":
        return RealtimeMethodConfig(prefix_attention_schedule="zeros")
    raise ValueError(f"Unknown method: {method_name}")


def _execute_horizons_for_delay(config: EvalConfig, inference_delay: int, chunk_size: int) -> range:
    min_execute_horizon = max(1, inference_delay)
    max_execute_horizon = min(chunk_size - inference_delay, config.max_execute_horizon)
    if config.execute_horizon_mode == "sweep":
        return range(min_execute_horizon, max_execute_horizon + 1)
    if config.execute_horizon_mode == "delay":
        return range(min_execute_horizon, min_execute_horizon + 1)
    if config.execute_horizon_mode == "fixed":
        if not (min_execute_horizon <= config.execute_horizon <= max_execute_horizon):
            raise ValueError(
                f"execute_horizon must be in [{min_execute_horizon}, {max_execute_horizon}] for "
                f"inference_delay={inference_delay}, action_chunk_size={chunk_size}; "
                f"got {config.execute_horizon}"
            )
        return range(config.execute_horizon, config.execute_horizon + 1)
    raise ValueError(f"Unknown execute_horizon_mode: {config.execute_horizon_mode}")


def eval(
    config: EvalConfig,
    env: kenv.environment.Environment,
    rng: jax.Array,
    level: kenv_state.EnvState,
    policy: _model.FlowPolicy,
    env_params: kenv_state.EnvParams,
    static_env_params: kenv_state.EnvParams,
    weak_policy: _model.FlowPolicy | None = None,
):
    env = train_expert.BatchEnvWrapper(
        wrappers.LogWrapper(wrappers.AutoReplayWrapper(train_expert.NoisyActionWrapper(env))), config.num_evals
    )
    render_video = train_expert.make_render_video(renderer_pixels.make_render_pixels(env_params, static_env_params))
    assert config.execute_horizon >= config.inference_delay, f"{config.execute_horizon=} {config.inference_delay=}"

    def execute_chunk(carry, _):
        def step(carry, action):
            rng, obs, env_state = carry
            rng, key = jax.random.split(rng)
            next_obs, next_env_state, reward, done, info = env.step(key, env_state, action, env_params)
            return (rng, next_obs, next_env_state), (done, env_state, info)

        rng, obs, env_state, action_chunk, n = carry
        rng, key = jax.random.split(rng)
        if isinstance(config.method, NaiveMethodConfig):
            next_action_chunk = policy.action(key, obs, config.num_flow_steps)
        elif isinstance(config.method, RealtimeMethodConfig):
            prefix_attention_horizon = policy.action_chunk_size - config.execute_horizon
            assert (
                config.inference_delay <= policy.action_chunk_size
                and prefix_attention_horizon <= policy.action_chunk_size
            ), f"{config.inference_delay=} {prefix_attention_horizon=} {policy.action_chunk_size=}"
            print(
                f"{config.execute_horizon=} {config.inference_delay=} "
                f"{prefix_attention_horizon=} {policy.action_chunk_size=}",
                flush=True,
            )
            next_action_chunk = policy.realtime_action(
                key,
                obs,
                config.num_flow_steps,
                action_chunk,
                config.inference_delay,
                prefix_attention_horizon,
                config.method.prefix_attention_schedule,
                config.method.max_guidance_weight,
            )
        elif isinstance(config.method, BIDMethodConfig):
            prefix_attention_horizon = policy.action_chunk_size - config.execute_horizon
            if config.method.bid_k is not None:
                assert weak_policy is not None, "weak_policy is required for BID"
            next_action_chunk = policy.bid_action(
                key,
                obs,
                config.num_flow_steps,
                action_chunk,
                config.inference_delay,
                prefix_attention_horizon,
                config.method.n_samples,
                bid_k=config.method.bid_k,
                bid_weak_policy=weak_policy if config.method.bid_k is not None else None,
            )
        else:
            raise ValueError(f"Unknown method: {config.method}")

        # we execute `inference_delay` actions from the *previously generated* action chunk, and then the remaining
        # `execute_horizon - inference_delay` actions from the newly generated action chunk
        action_chunk_to_execute = jnp.concatenate(
            [
                action_chunk[:, : config.inference_delay],
                next_action_chunk[:, config.inference_delay : config.execute_horizon],
            ],
            axis=1,
        )
        # throw away the first `execute_horizon` actions from the newly generated action chunk, to align it with the
        # correct frame of reference for the next scan iteration
        next_action_chunk = jnp.concatenate(
            [
                next_action_chunk[:, config.execute_horizon :],
                jnp.zeros((obs.shape[0], config.execute_horizon, policy.action_dim)),
            ],
            axis=1,
        )
        next_n = jnp.concatenate([n[config.execute_horizon :], jnp.zeros(config.execute_horizon, dtype=jnp.int32)])
        (rng, next_obs, next_env_state), (dones, env_states, infos) = jax.lax.scan(
            step, (rng, obs, env_state), action_chunk_to_execute.transpose(1, 0, 2)
        )
        # if config.inference_delay > 0:
        #     infos["match"] = jnp.mean(jnp.abs(fixed_prefix - action_chunk_to_execute))
        return (rng, next_obs, next_env_state, next_action_chunk, next_n), (dones, env_states, infos)

    rng, key = jax.random.split(rng)
    obs, env_state = env.reset_to_level(key, level, env_params)
    rng, key = jax.random.split(rng)
    action_chunk = policy.action(key, obs, config.num_flow_steps)  # [batch, horizon, action_dim]
    n = jnp.ones(action_chunk.shape[1], dtype=jnp.int32)
    scan_length = math.ceil(env_params.max_timesteps / config.execute_horizon)
    _, (dones, env_states, infos) = jax.lax.scan(
        execute_chunk,
        (rng, obs, env_state, action_chunk, n),
        None,
        length=scan_length,
    )
    dones, env_states, infos = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (dones, env_states, infos))
    assert dones.shape[0] >= env_params.max_timesteps, f"{dones.shape=}"
    return_info = {}
    for key in ["returned_episode_returns", "returned_episode_lengths", "returned_episode_solved"]:
        # only consider the first episode of each rollout
        first_done_idx = jnp.argmax(dones, axis=0)
        return_info[key] = infos[key][first_done_idx, jnp.arange(config.num_evals)].mean()
    for key in ["match"]:
        if key in infos:
            return_info[key] = jnp.mean(infos[key])
    video = render_video(jax.tree.map(lambda x: x[:, 0], env_states))
    return return_info, video


def main(
    run_path: str,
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
    output_dir: str | None = "eval_output",
):
    static_env_params = kenv_state.StaticEnvParams(**train_expert.LARGE_ENV_PARAMS, frame_skip=train_expert.FRAME_SKIP)
    env_params = kenv_state.EnvParams()
    levels = train_expert.load_levels(level_paths, static_env_params, env_params)
    static_env_params = static_env_params.replace(screen_dim=train_expert.SCREEN_DIM)

    env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=static_env_params)

    # load policies from best checkpoints by solve rate
    state_dicts = []
    weak_state_dicts = []
    for level_path in level_paths:
        level_name = level_path.replace("/", "_").replace(".json", "")
        log_dirs = list(filter(lambda p: p.is_dir() and p.name.isdigit(), pathlib.Path(run_path).iterdir()))
        log_dirs = sorted(log_dirs, key=lambda p: int(p.name))
        # load policy
        with (log_dirs[config.step] / "policies" / f"{level_name}.pkl").open("rb") as f:
            state_dicts.append(pickle.load(f))
        if config.weak_step is not None:
            with (log_dirs[config.weak_step] / "policies" / f"{level_name}.pkl").open("rb") as f:
                weak_state_dicts.append(pickle.load(f))
    state_dicts = jax.device_put(jax.tree.map(lambda *x: jnp.array(x), *state_dicts))
    if config.weak_step is not None:
        weak_state_dicts = jax.device_put(jax.tree.map(lambda *x: jnp.array(x), *weak_state_dicts))
    else:
        weak_state_dicts = None

    obs_dim = jax.eval_shape(env.reset_to_level, jax.random.key(0), jax.tree.map(lambda x: x[0], levels), env_params)[
        0
    ].shape[-1]
    action_dim = env.action_space(env_params).shape[0]

    mesh = jax.make_mesh((jax.local_device_count(),), ("x",))
    pspec = jax.sharding.PartitionSpec("x")
    sharding = jax.sharding.NamedSharding(mesh, pspec)

    @functools.partial(jax.jit, static_argnums=(0,), in_shardings=sharding, out_shardings=sharding)
    @functools.partial(shard_map.shard_map, mesh=mesh, in_specs=(None, pspec, pspec, pspec, pspec), out_specs=pspec)
    @functools.partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def _eval(config: EvalConfig, rng: jax.Array, level: kenv_state.EnvState, state_dict, weak_state_dict):
        policy = _model.FlowPolicy(
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=config.model,
            rngs=nnx.Rngs(rng),
        )
        graphdef, state = nnx.split(policy)
        state.replace_by_pure_dict(state_dict)
        policy = nnx.merge(graphdef, state)
        if weak_state_dict is not None:
            graphdef, state = nnx.split(policy)
            state.replace_by_pure_dict(weak_state_dict)
            weak_policy = nnx.merge(graphdef, state)
        else:
            weak_policy = None
        eval_info, _ = eval(config, env, rng, level, policy, env_params, static_env_params, weak_policy)
        return eval_info

    selected_methods = tuple(dict.fromkeys(_canonical_method_name(method_name) for method_name in config.methods))
    if not selected_methods:
        raise ValueError("config.methods must contain at least one method")
    config = dataclasses.replace(config, methods=selected_methods)

    rngs = jax.random.split(jax.random.key(seed), len(level_paths))
    results = collections.defaultdict(list)
    chunk_size = config.model.action_chunk_size
    if config.max_execute_horizon <= 0:
        raise ValueError(f"max_execute_horizon must be > 0, got {config.max_execute_horizon}")
    max_valid_inference_delay = min(chunk_size // 2, config.max_execute_horizon)
    max_inference_delay = (
        max_valid_inference_delay if config.max_inference_delay is None else config.max_inference_delay
    )
    if not (0 <= max_inference_delay <= max_valid_inference_delay):
        raise ValueError(
            f"max_inference_delay must be in [0, {max_valid_inference_delay}] for "
            f"action_chunk_size={chunk_size}, got {max_inference_delay}"
        )
    if not (0 <= config.min_inference_delay <= max_inference_delay):
        raise ValueError(
            f"min_inference_delay must be in [0, {max_inference_delay}], got {config.min_inference_delay}"
        )
    output_path = None
    if output_dir is not None:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_path = pathlib.Path(output_dir) / "results.csv"

    def write_results():
        if output_path is not None:
            pd.DataFrame(results).to_csv(output_path, index=False)

    for inference_delay in range(config.min_inference_delay, max_inference_delay + 1):
        for execute_horizon in _execute_horizons_for_delay(config, inference_delay, chunk_size):
            print(f"{inference_delay=} {execute_horizon=}", flush=True)
            for method_name in selected_methods:
                c = dataclasses.replace(
                    config,
                    inference_delay=inference_delay,
                    execute_horizon=execute_horizon,
                    method=_method_config(method_name),
                )
                out = jax.device_get(_eval(c, rngs, levels, state_dicts, weak_state_dicts))
                for i in range(len(level_paths)):
                    for k, v in out.items():
                        results[k].append(v[i])
                    results["delay"].append(inference_delay)
                    results["method"].append(method_name)
                    results["level"].append(level_paths[i])
                    results["execute_horizon"].append(execute_horizon)
                write_results()
    write_results()


if __name__ == "__main__":
    tyro.cli(main)
