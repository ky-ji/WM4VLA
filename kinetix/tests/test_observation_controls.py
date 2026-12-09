"""Temporal and noise-alignment tests for the observation controls."""

import dataclasses
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import numpy as np

from eval_observation_controls import EvalConfig
from eval_observation_controls import run_control_chunk
from eval_observation_controls import select_conditions


class NoisyToyEnv:
    def step(self, rng, state, action, params):
        del params
        time, obs = state
        noise = jax.random.normal(rng, obs.shape) * 0.1
        next_obs = obs + action * jnp.array([1.0, 2.0]) + noise
        next_time = time + 1
        info = {"obs": next_obs, "action": action, "time": next_time}
        return next_obs, (next_time, next_obs), jnp.zeros(1), jnp.zeros(1, dtype=bool), info


class ToyPolicy:
    action_dim = 1

    def action(self, rng, obs, num_flow_steps):
        del rng, num_flow_steps
        # Every coordinate affects the policy, exposing any hidden robot-state refresh.
        first = obs.sum(axis=-1)
        return first[:, None, None] + 100 * jnp.arange(16)[None, :, None]


class ObservationControlsTest(unittest.TestCase):
    def setUp(self):
        self.env = NoisyToyEnv()
        self.policy = ToyPolicy()
        self.obs = jnp.array([[10.0, 100.0]])
        self.carry = (
            jax.random.key(123), self.obs, (jnp.zeros(1, dtype=int), self.obs),
            jnp.arange(1.0, 17.0).reshape(1, 16, 1),
        )
        self.config = EvalConfig(inference_delay=2, execute_horizon=4)

    def run_mode(self, mode, config=None):
        return run_control_chunk(config or self.config, mode, self.env, self.policy, None, self.carry)

    def test_shards_cover_the_original_sweep_without_overlap(self):
        full = select_conditions(EvalConfig())
        self.assertEqual(len(full), 44)
        self.assertEqual(full[0], (8, 8))
        shards = [
            select_conditions(EvalConfig(), [f"{d}:{h}" for d, h in full[offset::3]])
            for offset in range(3)
        ]
        self.assertEqual(set().union(*(set(s) for s in shards)), set(full))
        self.assertEqual(sum(map(len, shards)), len(full))
        with self.assertRaises(ValueError):
            select_conditions(EvalConfig(), ["8:7"])
        with self.assertRaises(ValueError):
            select_conditions(EvalConfig(), ["8:8", "8:8"])

    def test_stale_keeps_every_coordinate_and_prefix_is_identical(self):
        stale, stale_info, stale_obs = self.run_mode("stale")
        oracle, oracle_info, oracle_obs = self.run_mode("oracle")
        np.testing.assert_array_equal(stale_obs, self.obs)
        np.testing.assert_array_equal(stale_info[1]["obs"][:2], oracle_info[1]["obs"][:2])
        np.testing.assert_array_equal(oracle_obs, oracle_info[1]["obs"][1])
        self.assertTrue(np.all(np.asarray(oracle_obs) != np.asarray(stale_obs)))
        np.testing.assert_array_equal(stale[2][0], [4])
        np.testing.assert_array_equal(oracle[2][0], [4])
        np.testing.assert_array_equal(stale_info[1]["action"][:2, 0, 0], [1, 2])

    def test_new_chunk_starts_at_zero_and_buffer_is_shifted_by_new_steps(self):
        for mode in ("stale", "oracle"):
            carry, (_, info), selected_obs = self.run_mode(mode)
            first_action = float(selected_obs.sum())
            np.testing.assert_allclose(info["action"][2:, 0, 0], [first_action, first_action + 100])
            np.testing.assert_allclose(carry[3][0, 0, 0], first_action + 200)
            np.testing.assert_array_equal(carry[3][0, -2:, 0], [0, 0])

    def test_zero_delay_is_bitwise_identical(self):
        c = dataclasses.replace(self.config, inference_delay=0)
        stale = self.run_mode("stale", c)
        oracle = self.run_mode("oracle", c)
        # Typed PRNG keys do not support conversion to numpy.
        np.testing.assert_array_equal(jax.random.key_data(stale[0][0]), jax.random.key_data(oracle[0][0]))
        for a, b in zip(jax.tree.leaves(stale[0][1:]), jax.tree.leaves(oracle[0][1:]), strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(jax.tree.leaves(stale[1:]), jax.tree.leaves(oracle[1:]), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_horizon_equal_to_delay_keeps_new_chunk_for_next_period(self):
        c = dataclasses.replace(self.config, inference_delay=8, execute_horizon=8)
        carry, (_, info), selected_obs = self.run_mode("oracle", c)
        np.testing.assert_array_equal(info["action"][:, 0, 0], np.arange(1, 9))
        np.testing.assert_allclose(carry[3][0, 0, 0], selected_obs.sum())
        np.testing.assert_array_equal(carry[2][0], [8])


if __name__ == "__main__":
    unittest.main()
