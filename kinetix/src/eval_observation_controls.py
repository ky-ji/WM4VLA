"""Paired full-observation controls with a common execution-aligned schedule.

Stale uses the entire observation at the start of inference. Oracle uses the
actual observation after executing the committed prefix, including the realized
action noise. Both start the newly generated chunk at index zero.
"""

import dataclasses
from datetime import datetime
from datetime import timezone
import functools
import hashlib
import json
import math
import pathlib
import pickle
import sys
import time
from typing import Literal
from typing import Sequence

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import kinetix.environment.env as kenv
import kinetix.environment.env_state as kenv_state
import kinetix.environment.wrappers as wrappers
import numpy as np
import pandas as pd
import tyro

import eval_flow
import model as _model
import train_expert


ObservationMode = Literal["stale", "oracle"]
DEFAULT_LEVELS = tuple(train_expert.Config().level_paths)
METRICS = ("returned_episode_lengths", "returned_episode_returns", "returned_episode_solved")


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    num_evals: int = 2048
    num_flow_steps: int = 5
    inference_delay: int = 0
    min_inference_delay: int = 0
    max_inference_delay: int = 8
    execute_horizon: int = 8
    max_execute_horizon: int = 8
    execute_horizon_mode: eval_flow.ExecuteHorizonMode = "sweep"
    longest_delay_first: bool = True
    model: _model.ModelConfig = _model.ModelConfig(action_chunk_size=16)


def run_control_chunk(config, observation, env, policy, env_params, carry):
    """Execute one period; return its actual transitions and selected policy input."""
    rng, source_obs, env_state, action_chunk = carry
    rng, policy_key = jax.random.split(rng)

    def step(step_carry, action):
        step_rng, obs, state = step_carry
        step_rng, key = jax.random.split(step_rng)
        next_obs, next_state, _, done, info = env.step(key, state, action, env_params)
        return (step_rng, next_obs, next_state), (done, info)

    # Advance the real rollout exactly once. Reusing this resulting state also
    # preserves the realized action noise; no independently sampled "future" is used.
    future_carry, prefix_info = jax.lax.scan(
        step,
        (rng, source_obs, env_state),
        action_chunk[:, : config.inference_delay].transpose(1, 0, 2),
    )
    if observation == "stale":
        policy_obs = source_obs  # Every coordinate remains stale, including the robot.
    elif observation == "oracle":
        policy_obs = future_carry[1]
    else:
        raise ValueError(f"Unknown observation mode: {observation}")

    future_actions = policy.action(policy_key, policy_obs, config.num_flow_steps)
    new_steps = config.execute_horizon - config.inference_delay
    next_carry, new_info = jax.lax.scan(
        step,
        future_carry,
        future_actions[:, :new_steps].transpose(1, 0, 2),
    )
    next_action_chunk = jnp.concatenate(
        [
            future_actions[:, new_steps:],
            jnp.zeros((source_obs.shape[0], new_steps, policy.action_dim), dtype=future_actions.dtype),
        ],
        axis=1,
    )
    infos = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), prefix_info, new_info)
    return (*next_carry, next_action_chunk), infos, policy_obs


def eval_control(config, observation, env, policy, rng, level, env_params):
    """Use the same wrappers, warm start and first-episode scoring as eval_flow."""
    env = train_expert.BatchEnvWrapper(
        wrappers.LogWrapper(wrappers.AutoReplayWrapper(train_expert.NoisyActionWrapper(env))),
        config.num_evals,
    )
    rng, key = jax.random.split(rng)
    obs, env_state = env.reset_to_level(key, level, env_params)
    rng, key = jax.random.split(rng)
    action_chunk = policy.action(key, obs, config.num_flow_steps)

    def execute(carry, _):
        next_carry, info, _ = run_control_chunk(config, observation, env, policy, env_params, carry)
        return next_carry, info

    _, (dones, infos) = jax.lax.scan(
        execute,
        (rng, obs, env_state, action_chunk),
        None,
        length=math.ceil(env_params.max_timesteps / config.execute_horizon),
    )
    dones, infos = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (dones, infos))
    first_done = jnp.argmax(dones, axis=0)
    out = {key: infos[key][first_done, jnp.arange(config.num_evals)] for key in METRICS}
    out["episode_completed"] = jnp.any(dones, axis=0)
    return out


def sha256(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = pathlib.Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def select_conditions(config, condition_pairs=()):
    """Return validated delay/horizon pairs, optionally a disjoint worker shard."""
    delays = list(range(config.min_inference_delay, config.max_inference_delay + 1))
    if config.longest_delay_first:
        delays = [delays[-1], *delays[:-1]]
    available = [
        (delay, horizon)
        for delay in delays
        for horizon in eval_flow._execute_horizons_for_delay(config, delay, config.model.action_chunk_size)
    ]
    if not condition_pairs:
        return available
    selected = [tuple(map(int, pair.split(":"))) for pair in condition_pairs]
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate condition pairs")
    if any(pair not in available for pair in selected):
        raise ValueError(f"Invalid condition pair; allowed pairs: {available}")
    return selected


def main(
    policies_dir: str,
    output_dir: str,
    observation: ObservationMode,
    config: EvalConfig = EvalConfig(),
    level_paths: Sequence[str] = DEFAULT_LEVELS,
    seed: int = 0,
    condition_pairs: Sequence[str] = (),
):
    """Evaluate one observation mode; run the other mode with identical arguments."""
    if config.num_evals < 1 or config.num_flow_steps < 1:
        raise ValueError("num_evals and num_flow_steps must be positive")
    chunk_size = config.model.action_chunk_size
    max_delay = min(chunk_size // 2, config.max_execute_horizon)
    if not (0 <= config.min_inference_delay <= config.max_inference_delay <= max_delay):
        raise ValueError(f"Delays must lie in [0, {max_delay}]")
    if not level_paths or len(set(level_paths)) != len(level_paths):
        raise ValueError("level_paths must be nonempty and unique")
    conditions = select_conditions(config, condition_pairs)
    output = pathlib.Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Existing evaluation at {output}; choose a new output directory")
    policy_paths = [
        pathlib.Path(policies_dir) / (level.replace("/", "_").replace(".json", "") + ".pkl")
        for level in level_paths
    ]
    for path in policy_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = {
        "observation": observation,
        "schedule": "committed prefix of D steps, then new chunk from index 0",
        "stale_scope": "entire source observation; no robot-state propagation",
        "oracle_source": "actual rollout after committed prefix, with realized noise",
        "delay_semantics": "source-to-execution delay in environment steps; no extra world-model latency",
        "config": dataclasses.asdict(config),
        "seed": seed,
        "levels": list(level_paths),
        "conditions": conditions,
        "requested_condition_pairs": list(condition_pairs),
        "initialization_device": "cpu_then_device_put",
        "policies_dir": str(pathlib.Path(policies_dir).resolve()),
        "policies": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in policy_paths],
        "sources": {
            str(p): sha256(p)
            for p in [pathlib.Path(__file__), pathlib.Path("src/eval_flow.py"),
                      pathlib.Path("src/model.py"), pathlib.Path("src/train_expert.py")]
        },
        "argv": sys.argv,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
    }
    write_json(output / "manifest.json", manifest)
    (output / "episodes").mkdir()
    (output / "status").write_text("running\n")
    print(json.dumps({"event": "starting", "mode": observation, "conditions": len(conditions),
                      "levels": len(level_paths), "trials_per_level": config.num_evals,
                      "devices": manifest["devices"]}), flush=True)

    try:
        static_params = kenv_state.StaticEnvParams(**train_expert.LARGE_ENV_PARAMS, frame_skip=train_expert.FRAME_SKIP)
        env_params = kenv_state.EnvParams()
        target_device = jax.devices()[0]
        # JSON decoding creates many small arrays. Prepare them on CPU to avoid
        # synchronizing with busy GPUs for every array, then transfer once.
        with jax.default_device(jax.devices("cpu")[0]):
            levels = train_expert.load_levels(level_paths, static_params, env_params)
            states = []
            for path in policy_paths:
                with path.open("rb") as handle:
                    states.append(pickle.load(handle))
            states = jax.tree.map(lambda *x: jnp.array(x), *states)
        levels, states = jax.device_put((levels, states), target_device)
        static_params = static_params.replace(screen_dim=train_expert.SCREEN_DIM)
        env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=static_params)
        obs_dim = jax.eval_shape(
            env.reset_to_level, jax.random.key(0), jax.tree.map(lambda x: x[0], levels), env_params
        )[0].shape[-1]
        action_dim = env.action_space(env_params).shape[0]

        @functools.partial(jax.jit, static_argnums=(0,))
        @functools.partial(jax.vmap, in_axes=(None, 0, 0, 0))
        def evaluate(c, rng, level, state_dict):
            policy = _model.FlowPolicy(obs_dim=obs_dim, action_dim=action_dim, config=c.model, rngs=nnx.Rngs(rng))
            graph, state = nnx.split(policy)
            state.replace_by_pure_dict(state_dict)
            policy = nnx.merge(graph, state)
            return eval_control(c, observation, env, policy, rng, level, env_params)

        rngs = jax.random.split(jax.random.key(seed), len(level_paths))
        rows = []
        summary = []
        started = time.monotonic()
        for index, (delay, horizon) in enumerate(conditions):
            print(json.dumps({"event": "condition_start", "index": index + 1,
                              "delay": delay, "execute_horizon": horizon}), flush=True)
            c = dataclasses.replace(config, inference_delay=delay, execute_horizon=horizon)
            condition_start = time.monotonic()
            out = jax.device_get(evaluate(c, rngs, levels, states))
            if not np.all(out["episode_completed"]):
                raise RuntimeError("An episode did not terminate; refusing to score incomplete trials")
            np.savez_compressed(
                output / "episodes" / f"delay_{delay:02d}_horizon_{horizon:02d}.npz",
                level=np.asarray(level_paths), **out,
            )
            for level_index, level in enumerate(level_paths):
                row = {
                    "method": observation, "seed": seed, "level": level,
                    "delay": delay, "execute_horizon": horizon, "num_evals": config.num_evals,
                    "successes": int(np.sum(out["returned_episode_solved"][level_index])),
                }
                row.update({key: float(np.mean(out[key][level_index])) for key in METRICS})
                rows.append(row)
            pd.DataFrame(rows).to_csv(output / "results.csv.tmp", index=False)
            (output / "results.csv.tmp").replace(output / "results.csv")
            entry = {
                "delay": delay, "execute_horizon": horizon,
                "solve_rate": float(np.mean(out["returned_episode_solved"])),
                "successes": int(np.sum(out["returned_episode_solved"])),
                "trials": len(level_paths) * config.num_evals,
                "wall_seconds": time.monotonic() - condition_start,
            }
            summary.append(entry)
            write_json(output / "summary.json", summary)
            write_json(output / "progress.json", {
                "completed_conditions": index + 1, "total_conditions": len(conditions),
                "elapsed_seconds": time.monotonic() - started, "latest": entry,
            })
            print(json.dumps({"event": "condition_complete", **entry}), flush=True)
        (output / "status").write_text("completed\n")
        print(json.dumps({"event": "completed", "conditions": len(conditions),
                          "wall_seconds": time.monotonic() - started}), flush=True)
    except BaseException:
        (output / "status").write_text("failed\n")
        raise


if __name__ == "__main__":
    tyro.cli(main)
