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
from nist_sim.compound_v08 import (
    LYING_EXTRA, REWORK_EXTRA, STEP_BUDGET_V08, TIER_CFG_V08, WAVE_EXTRA,
    compound_score_v08, step_results_v08,
)
from nist_sim.compound_v09 import (
    AssemblyVEpisode,
    compound_record_events_v09,
    horizon_v09,
    sample_compound_v09,
)
from nist_sim.reserve import PHYSICAL_RANGE_BOUNDS, reserved_from_secret

import pytest


@pytest.fixture(autouse=True)
def v09_profile():
    from unittest.mock import patch
    with patch.dict(os.environ, {"NIST_PROFILE": "v09"}):
        yield


def test_referee_default_is_v09_and_older_profiles_remain_selectable():
    source = (ROOT / "referee/referee.py").read_text()
    assert 'os.environ.setdefault("NIST_PROFILE", "v09")' in source
    from nist_sim.profile import get
    assert get("v09").name == "v09"
    assert get("v08").name == "v08"
    assert get("v07").name == "v07"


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
    assert get("v09").steps_per_part == 0  # per-kind horizon_v09, not a fixed step budget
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


def test_horizon_uses_public_per_kind_budget_with_legacy_ceiling():
    _, conds = sample_compound_v09(7, 8, "public")
    assert all(c.max_steps == 920 for c in conds)
    for cond in conds:
        spec = cond.compound
        budget = 0
        for step in spec.steps:
            budget += STEP_BUDGET_V08[step.kind]
            if step.kind in ("insert", "rework") and cond.pegs[step.peg].start_type == "lying":
                budget += LYING_EXTRA
            if step.kind == "rework":
                budget += REWORK_EXTRA
        expected = min(920, max(400, int(TIER_CFG_V08[spec.tier]["slack"] * budget)
                       + WAVE_EXTRA * max(0, spec.n_waves - 1)))
        assert cond.max_steps == horizon_v09(cond, spec) == expected
        ep = AssemblyVEpisode(cond, np.random.default_rng(8))
        assert ep.c.max_steps == expected
        assert not ep.done
        obs = ep.observe(np.random.default_rng(8))
        assert obs.shape == (320,) and np.isfinite(obs).all()


def test_horizon_reset_regeneration_preserves_formula_and_fixed_limit():
    _, conds = sample_compound_v09(7, 1, "public")
    original = copy.deepcopy(conds[0])
    for _ in range(32):
        ep = AssemblyVEpisode(copy.deepcopy(original), np.random.default_rng(8))
        expected = horizon_v09(ep.c, ep.cs)
        assert ep.c.max_steps == expected
        initial = ep.observe(np.random.default_rng(9))
        while not ep.done:
            ep.step(np.zeros(5))
        assert ep.steps == expected
        assert ep.terminal_reason == "time_limit"
        assert compound_score_v08(ep)["score"] == 0.0
        assert all(row["credit"] == 0.0 for row in step_results_v08(ep))
        # Task/history fields can change, but the 320-float observation contract
        # and fixed reset horizon cannot be extended by action or idle behavior.
        assert np.isfinite(initial).all() and initial.shape == (320,)
        assert ep.c.max_steps == expected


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
        assert live_lo <= lo and live_hi >= hi
    path = tmp_path / "reserved.json"
    path.write_text(json.dumps(private))
    monkeypatch.setattr(C, "RESERVED_PATH", path)
    _, conds = C.sample_episodes(7, 8, "live")
    assert any(s.shape in C.HELD_OUT_SHAPES for c in conds for s in c.slots)
    assert C.build_salt() == [private["salt"]]
    for c in conds:
        assert set(c.public()) == set(dataclasses.replace(c, slots=[], pegs=[], clutter=[]).public())


def test_256_secrets_produce_physical_live_ranges_and_episode_values(monkeypatch, tmp_path):
    """Sweep range expansion and final post-stretch values, not just raw JSON."""
    public = C.active_ranges()
    for index in range(256):
        private = reserved_from_secret(f"local-range-sweep-{index}")
        assert set(private["live_ranges"]) == set(PHYSICAL_RANGE_BOUNDS) == set(public)
        for name, (lo, hi) in private["live_ranges"].items():
            floor, ceiling = PHYSICAL_RANGE_BOUNDS[name]
            assert np.isfinite([lo, hi]).all()
            assert floor <= lo <= hi <= ceiling, (index, name, lo, hi)
            # Secret widening remains a superset of every public range.
            assert lo <= public[name][0] and hi >= public[name][1]
        path = tmp_path / f"reserved-{index}.json"
        path.write_text(json.dumps(private))
        monkeypatch.setattr(C, "RESERVED_PATH", path)
        # Sample a different deterministic public round for each generated
        # private realization. No realized secret or range enters assertions,
        # test logs, fixtures, or the repository.
        _, conds = sample_compound_v09(7 + 2 * index, 1, "live")
        for cond in conds:
            for name, (floor, ceiling) in PHYSICAL_RANGE_BOUNDS.items():
                if name == "peg_bias_delta":
                    continue  # checked against each independently directed residual below
                if name in ("pose_bias_xy", "pose_bias_yaw"):
                    # The scalar range is a magnitude; the realized episode
                    # stores a signed angle or a two-vector with independent
                    # direction. Later event rebias can add a bounded vector.
                    value = np.asarray(getattr(cond, name), dtype=float)
                    if name == "pose_bias_xy":
                        value = np.linalg.norm(value)
                    else:
                        value = abs(value)
                else:
                    value = np.asarray(getattr(cond, name), dtype=float)
                assert np.isfinite(value).all(), (index, name)
                assert ((floor <= value) & (value <= ceiling)).all(), (index, name, value)
            for delta in cond.peg_bias_delta_list:
                assert 0 <= np.linalg.norm(delta) <= 0.025
            assert cond.peg_mass > 0 and cond.friction >= 0.15
            assert cond.gain_scale > 0 and cond.act_lag > 0
            assert 0 < cond.damping_scale <= 2.1
            assert 0 <= cond.act_delay <= 4
            assert 0 <= cond.sensor_latency <= 4
            assert 0 <= cond.dropout_prob <= 1
            assert cond.obs_noise > 0 and cond.obs_noise_rad > 0
            assert 0 <= cond.backlash < 0.004
            assert 0.25 <= cond.chamfer <= 1.15
            assert 0.00010 <= cond.clearance <= 0.00068
            for name in ("slot_bias_list", "clutter_bias_list"):
                for delta in getattr(cond, name):
                    assert np.linalg.norm(delta) <= PHYSICAL_RANGE_BOUNDS["pose_bias_xy"][1]
            assert all(abs(value) <= PHYSICAL_RANGE_BOUNDS["pose_bias_yaw"][1]
                       for value in cond.slot_bias_yaw_list)


def test_event_multipliers_respect_physical_domains():
    _, conds = sample_compound_v09(7, 1, "public")
    ep = AssemblyVEpisode(copy.deepcopy(conds[0]), np.random.default_rng(8))
    ep._backlash = PHYSICAL_RANGE_BOUNDS["backlash"][1]
    ep._fire_event({"kind": "backlash", "scale": 2.4})
    assert ep._backlash == PHYSICAL_RANGE_BOUNDS["backlash"][1]
    ep._backlash = -1.0
    ep._fire_event({"kind": "backlash", "scale": 2.4})
    assert ep._backlash == 0.0
    ep._bias_drift = PHYSICAL_RANGE_BOUNDS["bias_drift"][1]
    ep._fire_event({"kind": "sensor", "steps": 4, "drift": 1.8})
    assert ep._bias_drift == PHYSICAL_RANGE_BOUNDS["bias_drift"][1]
    assert ep._sensor_latency == 4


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
    # N action steps of latency means N stale responses. Observation calls
    # alone do not advance the queue. Compare with the base public boundary.
    from nist_sim.compound_v08 import AssemblyIVEpisode
    raw = AssemblyIVEpisode.observe(ep, np.random.default_rng(10))
    delayed = ep.observe(np.random.default_rng(10))
    np.testing.assert_array_equal(delayed[:16], raw[:16])
    assert len(ep._sensor_history) == 3
    for _ in range(2):
        ep.step(np.zeros(5))
        current = AssemblyIVEpisode.observe(ep, np.random.default_rng(13))
        delayed = ep.observe(np.random.default_rng(13))
        np.testing.assert_array_equal(delayed[:16], raw[:16])
    expected = ep._sensor_history[1].copy()
    ep.step(np.zeros(5))
    current = AssemblyIVEpisode.observe(ep, np.random.default_rng(13))
    delayed = ep.observe(np.random.default_rng(13))
    np.testing.assert_array_equal(delayed[:16], expected[:16])
    assert not np.array_equal(delayed[:16], current[:16])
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


def test_layout_retries_restore_condition_and_respect_final_board_pose(monkeypatch):
    import dataclasses
    from nist_sim import compound_v09 as v09
    _, conds = sample_compound_v09(7, 1, "live")
    cond = copy.deepcopy(conds[0])
    before = dataclasses.asdict(cond)
    original = v09._space_free_parts_v09
    calls = 0

    def fail_once(rng, candidate, spec):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("intentional placement retry")
        original(rng, candidate, spec)

    monkeypatch.setattr(v09, "_space_free_parts_v09", fail_once)
    v09._regenerate_layout_v09(np.random.default_rng(18), cond, cond.compound.tier)
    assert calls == 2
    assert len(cond.pegs) <= C.N_SLOTS
    assert len(cond.slot_bias_list) == len(cond.pegs)
    assert len(cond.peg_bias_delta_list) == len(cond.pegs)
    for slot in cond.slots:
        x, y = C.slot_world_xy(cond.board_xy, cond.board_yaw, slot)
        assert abs(x) + slot.outer_radius() <= 0.135
        assert abs(y) + slot.outer_radius() <= 0.135
    assert len(before["slots"]) == len(cond.slots)


def test_time_bonus_uses_capped_horizon_and_leaves_legacy_score_unchanged():
    from nist_sim.compound_v08 import _time_horizon_v08, step_credit_v08, step_results_v08
    _, conds = sample_compound_v09(7, 1, "public")
    cond = copy.deepcopy(conds[0])
    cond.max_steps = 2400
    ep = AssemblyVEpisode(cond, np.random.default_rng(8))
    assert _time_horizon_v08(ep) == 920
    assert step_credit_v08(True, True, 600, _time_horizon_v08(ep)) == pytest.approx(
        0.8 + 0.2 * (1 - 600 / 920)
    )
    ep.step_done[0] = True
    ep.step_done_at[0] = 600
    ep.step_in_order[0] = True
    ep.done = True
    ep._finalized = True
    assert step_results_v08(ep)[0]["credit"] == round(
        0.8 + 0.2 * (1 - 600 / 920), 5
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NIST_PROFILE", "v08")
        assert _time_horizon_v08(ep) == 2400
        assert step_credit_v08(True, True, 600, ep.c.max_steps) == pytest.approx(0.95)


def test_reset_retry_rebuilds_from_original_pegs_and_published_board(monkeypatch):
    from nist_sim import compound_v09 as v09
    from nist_sim.compound_v08 import AssemblyIVEpisode as BaseEpisode
    _, conds = sample_compound_v09(7, 1, "public")
    original = copy.deepcopy(conds[0])
    original_base = getattr(original, "_v09_base", None)
    assert original_base is not None
    assert original_base.slot_bias_list == original.slot_bias_list[:len(original_base.slot_bias_list)]
    assert original_base.act_lag == original.act_lag
    calls = 0
    base_episode = v09.AssemblyIVEpisode

    original_regenerate = v09._regenerate_layout_v09
    retry_bases = []

    def capture_retry(rng, cond, tier, base=None):
        if base is not None:
            retry_bases.append(copy.deepcopy(base))
        return original_regenerate(rng, cond, tier, base=base)

    monkeypatch.setattr(v09, "_regenerate_layout_v09", capture_retry)

    class FailFirstEpisode:
        def __new__(cls, cond, rng):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("intentional invalid spawn")
            return base_episode(cond, rng)

        @staticmethod
        def observe(ep, rng):
            return BaseEpisode.observe(ep, rng)

    monkeypatch.setattr(v09, "AssemblyIVEpisode", FailFirstEpisode)
    ep = v09.AssemblyVEpisode(copy.deepcopy(original), np.random.default_rng(8))
    assert calls == 2
    assert retry_bases
    assert dataclasses.asdict(retry_bases[0]) == dataclasses.asdict(original_base)
    assert len(ep.c.pegs) == len(original.pegs)
    assert ep.c.n_pegs == original.n_pegs
    assert ep.c.max_steps == original.max_steps
    assert ep.cs.tier == original.compound.tier
    assert len(ep.cs.steps) > 0
    assert len(ep.cs.collars) >= 0
    assert ep._sensor_history == []
    public = ep.c.public()
    original_public = original.public()
    assert public["n_pegs"] == original_public["n_pegs"]
    assert public["clutter_bucket"] == original_public["clutter_bucket"]
    assert public["difficulty_tier"] == original_public["difficulty_tier"]
    assert public["clearance_class"] == original_public["clearance_class"]


def test_lag_filters_actual_control_and_preserves_disturbance_delta():
    _, conds = sample_compound_v09(7, 1, "public")
    cond = copy.deepcopy(conds[0])
    cond.act_lag = 0.15
    ep = AssemblyVEpisode(cond, np.random.default_rng(9))
    before = ep.target.copy()
    ep.c.disturbance = 1.0
    ep.c.disturbance_target = "board"
    ep.c.disturbance_step = 0
    ep._apply_disturbance()
    disturbed = ep.target.copy()
    assert not np.array_equal(before, disturbed)
    ep.c.disturbance = 0.0
    ep.step(np.zeros(5))
    expected = before + 0.15 * (disturbed - before)
    # Keep the filtered actuator target applied to physics.
    np.testing.assert_allclose(ep.data.ctrl[:4], expected[:4], atol=1e-12)
    np.testing.assert_allclose(ep.target, disturbed, atol=1e-12)
    ep._fire_event({"kind": "lag", "scale": 0.25})
    assert ep._lag == 0.25


def test_lag_filters_policy_command_from_previous_filtered_target():
    _, conds = sample_compound_v09(7, 1, "public")
    cond = copy.deepcopy(conds[0])
    cond.act_lag = 0.15
    ep = AssemblyVEpisode(cond, np.random.default_rng(9))
    initial = ep.target.copy()
    action = np.array([0.75, -0.5, 0.25, 0.0, 0.0])
    ep._backlash = 0.0
    ep._act_delay = 0
    ep.c.disturbance = 0.0
    ep._disturbance_applied = True
    from nist_sim.env import DXYZ

    ep.step(action)
    increment = np.array([0.75 * DXYZ, -0.5 * DXYZ, 0.25 * DXYZ, 0.0])
    desired = initial + increment
    first = initial + 0.15 * increment
    np.testing.assert_allclose(ep.target, desired, atol=1e-12)
    np.testing.assert_allclose(ep.data.ctrl[:4], first, atol=1e-12)
    np.testing.assert_allclose(ep._command_target, first, atol=1e-12)

    ep.step(np.zeros(5))
    second = initial + (1.0 - 0.85**2) * increment
    np.testing.assert_allclose(ep.data.ctrl[:4], second, atol=1e-12)
    np.testing.assert_allclose(ep._command_target, second, atol=1e-12)


def test_delayed_sensor_snapshots_use_episode_rng_stream():
    _, conds = sample_compound_v09(7, 1, "public")
    cond = copy.deepcopy(conds[0])
    cond.sensor_latency = 2
    ep = AssemblyVEpisode(cond, np.random.default_rng(8))
    expected = np.random.default_rng(8)
    expected_snapshot_rng = np.random.default_rng(
        np.random.SeedSequence(
            entropy=0x56303953, spawn_key=(int(expected.integers(0, 2**63)),)
        )
    )
    # Construction consumes one snapshot to seed the latency queue.
    v09_base_observe(ep, expected_snapshot_rng)
    ep.step(np.zeros(5))
    queued = ep._sensor_history[-1]
    reference = v09_base_observe(ep, expected_snapshot_rng)
    np.testing.assert_array_equal(queued, reference)
    ep.step(np.zeros(5))
    assert not np.array_equal(ep._sensor_history[-1], queued)


def v09_base_observe(ep, rng):
    from nist_sim.compound_v08 import AssemblyIVEpisode
    return AssemblyIVEpisode.observe(ep, rng).astype(np.float64)


def test_lag_preserves_inherited_disturbance_target_delta():
    _, conds = sample_compound_v09(7, 1, "live")
    cond = copy.deepcopy(conds[0])
    cond.act_lag = 0.15
    ep = AssemblyVEpisode(cond, np.random.default_rng(9))
    before = ep.target.copy()
    ep.c.disturbance = 1.0
    ep.c.disturbance_target = "board"
    ep.c.disturbance_step = 0
    ep._apply_disturbance()
    disturbed = ep.target.copy()
    assert not np.array_equal(before, disturbed)
    ep.c.disturbance = 0.0
    ep.step(np.zeros(5))
    expected = before + 0.15 * (disturbed - before)
    np.testing.assert_allclose(ep.data.ctrl[:4], expected, atol=1e-12)
    np.testing.assert_allclose(ep.target, disturbed, atol=1e-12)


def test_sensor_latency_is_step_based_and_repeated_observations_are_stable():
    _, conds = sample_compound_v09(7, 1, "live")
    cond = copy.deepcopy(conds[0])
    cond.sensor_latency = 3
    ep = AssemblyVEpisode(cond, np.random.default_rng(8))
    initial = ep.observe(np.random.default_rng(10))
    for _ in range(4):
        repeated = ep.observe(np.random.default_rng(11))
        np.testing.assert_array_equal(repeated[:16], initial[:16])
        assert len(ep._sensor_history) == 3
    for _ in range(2):
        ep.step(np.zeros(5))
        delayed = ep.observe(np.random.default_rng(12))
        np.testing.assert_array_equal(delayed[:16], initial[:16])
    ep.step(np.zeros(5))
    delayed = ep.observe(np.random.default_rng(12))
    assert not np.array_equal(delayed[:16], initial[:16])
    assert len(ep._sensor_history) == 3
    ep._sensor_latency = 0
    ep._sensor_history.clear()
    for _ in range(3):
        current = ep.observe(np.random.default_rng(13))
        assert np.isfinite(current).all() and len(ep._sensor_history) == 0
