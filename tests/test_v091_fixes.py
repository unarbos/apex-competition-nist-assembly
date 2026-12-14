"""v0.9.1 bounded-horizon, live-build and reset-failure regressions."""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "referee"))
os.environ["NIST_PROFILE"] = "v09"

import referee as ref  # noqa: E402
ref = importlib.reload(ref)
from gym_v1.referee import RefereeContext  # noqa: E402
from nist_sim import compound_v09 as v09  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402


class ZeroPlayer:
    def reset(self, **kwargs):
        assert kwargs["config"]["obs_dim"] == 320

    def act(self, observation, deadline_ms):
        return [[0.0] * 5 for _ in observation]


def test_layout_regeneration_exhaustion_sets_deterministic_marker(monkeypatch):
    """The final regeneration exception is contained before episode construction."""
    _, conds = v09.sample_compound_v09(7, 1, "public")
    cond = conds[0]

    def exhaust(rng, conditions, tier, base=None):
        raise RuntimeError("v09 could not construct a complete assembly layout")

    monkeypatch.setattr(v09, "_regenerate_layout_v09", exhaust)
    graph = v09.make_compound_v09(np.random.default_rng(7), cond, cond.compound.tier)
    assert cond._v09_layout_exhausted is True
    assert cond._v09_base.act_lag == cond.act_lag
    assert graph is cond.compound
    with pytest.raises(RuntimeError, match="v09 layout exhausted"):
        v09.AssemblyVEpisode(cond, np.random.default_rng(7))


def test_forced_layout_exhaustion_returns_deterministic_reset_failure(tmp_path, monkeypatch):
    """An actual sampling exhaustion produces a zero row, not a missing result."""
    monkeypatch.setenv("NIST_PROFILE", "v09")
    # Other suites may reload this shared module under a legacy profile.
    importlib.reload(ref)
    monkeypatch.setattr(ref, "HISTORY_DIR", tmp_path / "history")
    original_sample = ref.sample_compound_v09

    def sample_with_exhaustion(seed, per_stratum, split):
        ranges, conds = original_sample(seed, per_stratum, split)
        conds[0]._v09_layout_exhausted = True
        return ranges, conds

    monkeypatch.setattr(ref, "sample_compound_v09", sample_with_exhaustion)
    ctx = RefereeContext(
        match_id="v091-layout-exhaustion", seed=7,
        config={"episodes_per_stratum": 1, "workers": 2, "record_stride": 0},
        player_urls=["http://unused.test"], num_players=1,
    )
    result = ref.NistLiteReferee().play_game(ctx, [ZeroPlayer()])
    rows = [json.loads(line) for line in (tmp_path / "history" / "episodes.jsonl").read_text().splitlines()][1:]
    assert len(rows) == 8
    assert rows[0]["format"] == "nist_lite_record/4"
    assert rows[0]["terminal_reason"] == "reset_failure"
    assert rows[0]["failure_reason"] == "reset_failure"
    assert rows[0]["score"] == 0.0
    assert rows[0]["steps"] == 0
    assert result.metadata["details"]["terminal_reasons"]["reset_failure"] == 1
    assert "worker_failure" not in result.metadata["details"]["terminal_reasons"]
    assert result.raw_scores == [0.0]
    assert result.metadata["details"]["player_fault"] is None
