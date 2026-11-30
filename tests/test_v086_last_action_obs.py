"""Last-action observation quantization on the live v08 and base Episode paths."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "referee"))
os.environ["NIST_PROFILE"] = "v08"

from nist_sim import profile  # noqa: E402
from nist_sim.compound_v08 import OBS_DIM_V08, AssemblyIVEpisode, sample_compound_v08  # noqa: E402
from nist_sim.conditions import episode_seed_sequence, sample_episodes  # noqa: E402
from nist_sim.env import (  # noqa: E402
    ACT_DIM,
    LAST_ACTION_OBS_QUANT,
    OBS_DIM,
    PROPRIO_DIM,
    Episode,
    quantize_last_action_obs,
)
from nist_sim.policies import StrongScripted  # noqa: E402

LAST_ACTION = slice(PROPRIO_DIM, PROPRIO_DIM + ACT_DIM)


@pytest.fixture(scope="module")
def v08_episode() -> AssemblyIVEpisode:
    _, conds = sample_compound_v08(7, 8, "live")
    return AssemblyIVEpisode(conds[0], np.random.default_rng(8))


def _observed_pair(e: Episode, left, right) -> tuple[np.ndarray, np.ndarray]:
    before, after = copy.deepcopy(e), copy.deepcopy(e)
    before.last_action = np.clip(np.asarray(left, dtype=float), -1.0, 1.0)
    first = before.observe(np.random.default_rng(123))
    after.last_action = np.clip(np.asarray(right, dtype=float), -1.0, 1.0)
    second = after.observe(np.random.default_rng(123))
    return first, second


def _assert_on_obs_grid(a: np.ndarray) -> None:
    np.testing.assert_allclose(a / LAST_ACTION_OBS_QUANT, np.round(a / LAST_ACTION_OBS_QUANT), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("right", [0.5004, 0.500499])
def test_v08_sub_quantum_actions_have_identical_observations(v08_episode, right):
    before, after = _observed_pair(
        v08_episode, [0.5, 0.0, 0.0, 0.0, 0.0], [right, 0.0, 0.0, 0.0, 0.0]
    )
    assert before.shape == (OBS_DIM_V08,)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(np.round(before, 6), np.round(after, 6))
    np.testing.assert_array_equal(before[LAST_ACTION], after[LAST_ACTION])
    _assert_on_obs_grid(before[LAST_ACTION].astype(np.float64))


def test_v08_full_quantum_difference_is_preserved(v08_episode):
    before, after = _observed_pair(
        v08_episode, [0.500, 0.0, 0.0, 0.0, 0.0], [0.501, 0.0, 0.0, 0.0, 0.0]
    )
    assert not np.array_equal(before[LAST_ACTION], after[LAST_ACTION])
    np.testing.assert_array_equal(np.round(before[LAST_ACTION].astype(np.float64), 6)[0], 0.500)
    np.testing.assert_array_equal(np.round(after[LAST_ACTION].astype(np.float64), 6)[0], 0.501)


def test_v08_quantization_is_after_clip(v08_episode):
    before, after = _observed_pair(
        v08_episode, [1.0 + 4e-4, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(before[LAST_ACTION], after[LAST_ACTION])
    np.testing.assert_array_equal(after[LAST_ACTION][0], 1.0)


def test_v08_referee_rounding_has_no_extra_drift(v08_episode):
    v08_episode.last_action = np.array([0.5004, -0.5004, 0.1234, -0.1234, 1.0])
    obs = v08_episode.observe(np.random.default_rng(9))
    np.testing.assert_array_equal(np.round(obs, 6)[LAST_ACTION], obs[LAST_ACTION])
    _assert_on_obs_grid(obs[LAST_ACTION].astype(np.float64))


def test_base_episode_and_clean_observation_use_same_helper():
    _, conds = sample_episodes(3, 1, "live")
    e = Episode(conds[0], np.random.default_rng(3))
    e.last_action = np.array([0.5004, -0.5004, 0.0, 0.0, 0.0])
    obs = e.observe(np.random.default_rng(123))
    assert obs.shape == (OBS_DIM,)
    np.testing.assert_array_equal(obs[LAST_ACTION], quantize_last_action_obs(e.last_action))
    _assert_on_obs_grid(obs[LAST_ACTION].astype(np.float64))
    np.testing.assert_array_equal(StrongScripted()._clean_obs(e)[LAST_ACTION], obs[LAST_ACTION])


def test_physics_command_and_delay_buffer_are_not_observation_quantized():
    assert profile.get("v08").action_quant == 0.0
    _, conds = sample_episodes(3, 1, "live")
    e = Episode(conds[0], np.random.default_rng(episode_seed_sequence(3, 0).spawn(1)[0]))
    assert e.action_quant == 0.0
    e._act_delay = 1
    e._act_buf.clear()
    e._act_buf.append(np.zeros(ACT_DIM))
    action = np.array([0.5004, 0.0, 0.0, 0.0, 0.0])
    expected_l2 = float(np.sum(action * action))
    e.step(action)
    np.testing.assert_array_equal(e.last_action, action)
    np.testing.assert_array_equal(e._act_buf[0], action)
    assert e.action_l2 == expected_l2
    target_after_first = e.target.copy()
    e.step(np.zeros(ACT_DIM))
    expected_target = target_after_first.copy()
    expected_target[0] += 0.5004 * 0.004 - e._backlash
    np.testing.assert_allclose(e.target[:3], expected_target[:3], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(e.last_action, np.zeros(ACT_DIM))
