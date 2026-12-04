"""Assembly V: generalization, privacy, deterministic physics and contract tests."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "referee"))

from nist_sim import conditions as C
from nist_sim.compound_v08 import compound_score_v08, step_results_v08
from nist_sim.compound_v09 import (
    AssemblyVEpisode,
    compound_record_events_v09,
    sample_compound_v09,
)
from nist_sim.reserve import reserved_from_secret

import pytest


@pytest.fixture(autouse=True)
def v09_profile():
    from unittest.mock import patch
    with patch.dict(os.environ, {"NIST_PROFILE": "v09"}):
        yield


def test_public_ranges_are_strictly_wider_than_v08():
    from nist_sim.compound_v08 import DYN_DELAY_EXTRA
    from nist_sim.profile import get
    from unittest.mock import patch
    with patch.dict(os.environ, {"NIST_PROFILE": "v08"}):
        v08 = C.active_ranges()
    with patch.dict(os.environ, {"NIST_PROFILE": "v09"}):
        v09 = C.active_ranges()
    assert set(v08) == set(v09)
    for name in set(v09) - {"disturbance", "pose_bias_yaw"}:
        assert (v09[name][1] - v09[name][0]) > (v08[name][1] - v08[name][0])
        assert v09[name][1] > v08[name][1]
    assert v09["clearance"][0] < v08["clearance"][0]
    assert v09["backlash"][0] < v08["backlash"][0]
    assert get("v09").action_quant == 0.0
    assert get("v09").physics_dt == get("v08").physics_dt
    assert DYN_DELAY_EXTRA == (0, 3)


def test_sampling_and_full_episode_repeat_are_deterministic():
    _, a = sample_compound_v09(7, 1, "live")
    _, b = sample_compound_v09(7, 1, "live")
    assert dataclasses.asdict(a[0]) == dataclasses.asdict(b[0])
    for cond_a, cond_b in zip(a, b):
        obs_a, obs_b = [], []
        for cond, obs in ((cond_a, obs_a), (cond_b, obs_b)):
            ss = C.episode_seed_sequence(7, 0)
            r1, r2 = (np.random.default_rng(s) for s in ss.spawn(2))
            ep = AssemblyVEpisode(cond, r1)
            obs.append(ep.observe(r2))
            for _ in range(12):
                ep.step(np.array([0.1234567, -0.2345678, 0.3456789, -0.4567891, 0.5678912]))
                if not ep.done:
                    obs.append(ep.observe(r2))
            assert compound_score_v08(ep)["score"] == 0.0
            assert all(row["credit"] == 0.0 for row in step_results_v08(ep))
        for x, y in zip(obs_a, obs_b):
            np.testing.assert_array_equal(x, y)


def test_zero_and_random_actions_earn_no_credit():
    _, conds = sample_compound_v09(19, 1, "live")
    for random in (False, True):
        ep = AssemblyVEpisode(conds[0], np.random.default_rng(4))
        rng = np.random.default_rng(5)
        while not ep.done:
            ep.step(rng.uniform(-1, 1, 5) if random else np.zeros(5))
        assert compound_score_v08(ep)["score"] == 0.0


def test_all_seed7_resets_and_action_echo():
    _, conds = sample_compound_v09(7, 8, "live")
    for i, cond in enumerate(conds):
        before = dataclasses.asdict(cond)
        ep = AssemblyVEpisode(cond, np.random.default_rng(C.episode_seed_sequence(7, i).spawn(1)[0]))
        assert dataclasses.asdict(cond) == before
        assert ep.peg_parked == [wave > 0 for wave in ep.cs.peg_wave]
        assert ep.collar_parked == [collar.wave > 0 for collar in ep.cs.collars]
        for j, peg in enumerate(cond.pegs):
            if peg.start_type == "grasped":
                continue
            expected = np.asarray(peg.offset_xy) + (peg.spec.x, peg.spec.y)
            assert np.isfinite(expected).all()
        action = np.array([0.5004, -0.500499, 0.1234567, -0.1234567, 1.0004])
        ep.step(action)
        obs = ep.observe(np.random.default_rng(123))
        assert obs.shape == (320,) and obs.dtype == np.float32
        assert np.isfinite(obs).all()
        np.testing.assert_array_equal(obs[16:21], np.clip(action, -1, 1).astype(np.float32))
        assert ep.c.act_lag >= 0.15 and ep.c.act_lag <= 0.70
        assert 0 <= ep._sensor_latency <= 4
        # Hidden scales never enter public conditions or event records.
        public = json.dumps(ep.c.public())
        assert "act_lag" not in public and "damping_scale" not in public and "sensor_latency" not in public


def test_public_dev_cannot_emit_held_out_families():
    _, conds = sample_compound_v09(7, 8, "live")
    for cond in conds:
        assert {s.shape for s in cond.slots} <= set(C.LIVE_SHAPES)
        assert {p.shape() for p in cond.pegs} <= set(C.LIVE_SHAPES)


def test_reserved_private_build_is_wider_and_live_families_private(monkeypatch, tmp_path):
    from unittest.mock import patch
    with patch.dict(os.environ, {"NIST_PROFILE": "v09"}):
        private = reserved_from_secret("structural-test-only")
        public = C.active_ranges()
    assert private["version"] == 3 and private["profile"] == "v09"
    for name, (lo, hi) in public.items():
        live_lo, live_hi = private["live_ranges"][name]
        assert live_lo < lo and live_hi > hi
    path = tmp_path / "reserved.json"
    path.write_text(json.dumps(private))
    monkeypatch.setattr(C, "RESERVED_PATH", path)
    _, conds = C.sample_episodes(7, 8, "live")
    assert any(s.shape in C.HELD_OUT_SHAPES for c in conds for s in c.slots)
    assert C.build_salt() == [private["salt"]]
    for c in conds:
        assert set(c.public()) == set(dataclasses.replace(c, slots=[], pegs=[], clutter=[]).public())


def test_reserved_split_rejects_unprovisioned_development_build():
    import pytest
    with pytest.raises(RuntimeError, match="no reserved ranges"):
        C.sample_episodes(7, 1, "reserved")


def test_event_allowlist_excludes_hidden_scales():
    rows = compound_record_events_v09([
        {"kind": "damping", "scale": 2.0, "step": 12},
        {"kind": "backlash", "scale": 1.5, "step": 14},
        {"kind": "sensor", "steps": 4, "drift": 1.4, "step": 20},
    ])
    assert rows == [{"kind": "damping", "step": 12}, {"kind": "backlash", "step": 14}, {"kind": "sensor", "step": 20}]


def test_observation_layout_and_latency_have_no_hidden_channels():
    _, conds = sample_compound_v09(7, 1, "live")
    cond = copy.deepcopy(conds[0])
    cond.sensor_latency = 3
    ep = AssemblyVEpisode(cond, np.random.default_rng(8))
    obs = ep.observe(np.random.default_rng(9))
    assert len(obs) == 320
    assert len(ep._sensor_history) == 3
    # N steps of latency means N stale responses, not N + 1 duplicate
    # initial responses. Compare with the exact base-class public boundary.
    from nist_sim.compound_v08 import AssemblyIVEpisode
    raw = AssemblyIVEpisode.observe(ep, np.random.default_rng(10))
    delayed = ep.observe(np.random.default_rng(10))
    np.testing.assert_array_equal(delayed[:16], raw[:16])
    assert len(ep._sensor_history) == 3
    ep.step(np.zeros(5))
    for _ in range(2):
        current = AssemblyIVEpisode.observe(ep, np.random.default_rng(13))
        delayed = ep.observe(np.random.default_rng(13))
        np.testing.assert_array_equal(delayed[:16], raw[:16])
    current = AssemblyIVEpisode.observe(ep, np.random.default_rng(13))
    delayed = ep.observe(np.random.default_rng(13))
    np.testing.assert_array_equal(delayed[:16], current[:16])
    assert not np.array_equal(delayed[:16], raw[:16])
    ep_zero = AssemblyVEpisode(cond, np.random.default_rng(8))
    ep_zero._sensor_latency = 0
    ep_zero._sensor_history.clear()
    zero_current = AssemblyIVEpisode.observe(ep_zero, np.random.default_rng(14))
    zero_delayed = ep_zero.observe(np.random.default_rng(14))
    np.testing.assert_array_equal(zero_delayed[:16], zero_current[:16])
    prev = AssemblyVEpisode.observe
    seen = []
    def guarded(self, noise_rng):
        result = prev(self, noise_rng)
        seen.append(result)
        assert len(result) == 320
        return result
    AssemblyVEpisode.observe = guarded
    try:
        cond2 = copy.deepcopy(conds[0])
        cond2.sensor_latency = 3
        ep2 = AssemblyVEpisode(cond2, np.random.default_rng(8))
        ep2.observe(np.random.default_rng(9))
        ep2.step(np.zeros(5))
        ep2.observe(np.random.default_rng(9))
        assert len(seen) >= 2 and all(np.isfinite(x).all() for x in seen)
    finally:
        AssemblyVEpisode.observe = prev
    # Only physical feedback is delayed; task and full-precision action echo are current.
    assert ep._sensor_history[0].shape == (320,)
