"""v0.8.7 preserves the full-precision last-action observation echo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "referee"))
os.environ["NIST_PROFILE"] = "v08"

from nist_sim import profile  # noqa: E402
from nist_sim.compound_v08 import OBS_DIM_V08, AssemblyIVEpisode, sample_compound_v08  # noqa: E402
from nist_sim.conditions import episode_seed_sequence, sample_episodes  # noqa: E402
from nist_sim.env import ACT_DIM, OBS_DIM, PROPRIO_DIM, Episode  # noqa: E402
from nist_sim.policies import StrongScripted  # noqa: E402

LAST_ACTION = slice(PROPRIO_DIM, PROPRIO_DIM + ACT_DIM)


def test_v08_echo_is_clipped_applied_action_at_float32_precision():
    assert profile.get("v08").action_quant == 0.0
    _, conds = sample_compound_v08(7, 8, "live")
    ep = AssemblyIVEpisode(conds[0], np.random.default_rng(8))
    action = np.array([0.5004, -0.500499, 0.1234567, -0.1234567, 1.0004])
    ep.step(action)
    expected = np.clip(action, -1.0, 1.0).astype(np.float32)
    np.testing.assert_array_equal(ep.last_action, np.clip(action, -1.0, 1.0))
    obs = ep.observe(np.random.default_rng(123))
    assert obs.shape == (OBS_DIM_V08,)
    assert obs.dtype == np.float32
    np.testing.assert_array_equal(obs[LAST_ACTION], expected)


def test_base_and_clean_observations_preserve_full_precision_echo():
    _, conds = sample_episodes(3, 1, "live")
    ep = Episode(conds[0], np.random.default_rng(3))
    action = np.array([0.5004, -0.500499, 0.0, 0.0, 0.0])
    ep.step(action)
    obs = ep.observe(np.random.default_rng(123))
    assert obs.shape == (OBS_DIM,)
    np.testing.assert_array_equal(obs[LAST_ACTION], action.astype(np.float32))
    np.testing.assert_array_equal(StrongScripted()._clean_obs(ep)[LAST_ACTION], ep.last_action)


def test_full_precision_echo_does_not_quantize_physics_or_delay_buffer():
    _, conds = sample_episodes(3, 1, "live")
    ep = Episode(conds[0], np.random.default_rng(episode_seed_sequence(3, 0).spawn(1)[0]))
    assert ep.action_quant == 0.0
    ep._act_delay = 1
    ep._act_buf.clear()
    ep._act_buf.append(np.zeros(ACT_DIM))
    action = np.array([0.5004, 0.0, 0.0, 0.0, 0.0])
    expected_l2 = float(np.sum(action * action))
    ep.step(action)
    np.testing.assert_array_equal(ep.last_action, action)
    np.testing.assert_array_equal(ep._act_buf[0], action)
    assert ep.action_l2 == expected_l2
    target_after_first = ep.target.copy()
    ep.step(np.zeros(ACT_DIM))
    expected_target = target_after_first.copy()
    expected_target[0] += 0.5004 * 0.004 - ep._backlash
    np.testing.assert_allclose(ep.target[:3], expected_target[:3], rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(ep.last_action, np.zeros(ACT_DIM))
