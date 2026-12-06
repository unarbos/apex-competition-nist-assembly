"""Task profile switch (``NIST_PROFILE``).

The breaking v0.9 draft is selectable with ``NIST_PROFILE=v09`` (Assembly V).
The unreleased draft retains the released ``v08`` image/default while calibration is
in progress, so the existing workflow need not change. Activation must select v09
in the reviewed release configuration. ``v08`` /
``v07`` / ``v06`` remain selectable for A/B and regression. ``v05`` is the library default when nothing sets the env and
reproduces the v0.5.x single-stage task bit for bit. Code reads the active profile through
:data:`ACTIVE`.

Wired fields: ``physics_dt``, ``action_quant``, and (as of v0.7.1) ``clearance`` via
``conditions.active_ranges()``. ``n_slots``, ``k_values``, ``collars``, ``depth_patch`` remain
design targets kept for docs/calibration — they are not yet read by ``conditions`` / ``env``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Same path the Dockerfile writes for release builds (see conditions.RESERVED_PATH default).
_RESERVED_PATH = Path(os.environ.get("NIST_RESERVED_PATH", Path(__file__).with_name("reserved.json")))


def _release_build() -> bool:
    """True when the image was built with a held-out secret (reserved.json present)."""
    return _RESERVED_PATH.is_file()


@dataclass(frozen=True)
class Profile:
    name: str
    # --- wired ---
    # Referee-side action quantization step (0 = off). Each action component is snapped to a
    # multiple of ``action_quant`` after clipping, so policies that behave the same up to tiny
    # numeric differences produce identical commands, trajectories and scores.
    action_quant: float = 0.0
    # Physics timestep (s); control stays 25 Hz. 0.001 = v0.5 (40 substeps). 0.002 halves the cost.
    physics_dt: float = 0.001
    # --- v0.6 targets (not wired yet) ---
    n_slots: int = 8
    k_values: tuple[int, ...] = (3, 4, 5, 6)
    clearance: tuple[float, float] = (0.00025, 0.0008)
    steps_per_part: int = 280
    episodes_per_round: int = 128
    depth_patch: int = 0  # wrist height-map side length (0 = no depth obs)
    policy_state_dim: int = 0  # recurrent state carried by the referee (0 = memoryless)
    collars: bool = False
    held_out_families_per_round: int = 0

    def public(self) -> dict:
        return asdict(self)


PROFILES: dict[str, Profile] = {
    "v05": Profile(name="v05"),
    "v06": Profile(
        name="v06",
        physics_dt=0.002,  # 500 Hz: ~-40% cost per step, privileged score within noise (calib r3)
        action_quant=0.0,  # off until the stateful-policy protocol lands (rounding alone breaks memoryless policies)
        n_slots=12,
        k_values=(4, 6, 8),
        # Hi stays off coarse midpoints (0.000325 / 0.0005 / 0.0007) so records never
        # publish a coarse clearance that equals the exact episode value by clamp.
        clearance=(0.00010, 0.00048),
        steps_per_part=240,
        episodes_per_round=96,
        depth_patch=16,
        policy_state_dim=256,
        collars=True,
        held_out_families_per_round=2,
    ),
    # v0.7 "Assembly III" (live 0.7.0–0.7.5): denser graphs, screw/key gates.
    "v07": Profile(
        name="v07",
        physics_dt=0.002,
        action_quant=0.0,
        n_slots=12,
        k_values=(4, 6, 8),
        # Slightly looser than v06 so privileged seating is reliable; hardness is in screw/key.
        # Hi 0.00068 stays below the loose coarse midpoint 0.0007 (record privacy).
        clearance=(0.00020, 0.00068),
        steps_per_part=200,
        episodes_per_round=64,
        depth_patch=16,
        policy_state_dim=256,
        collars=True,
        held_out_families_per_round=2,
    ),
    # v0.8 "Assembly IV" (live default as of 0.8.0): long procedural blueprints, equal-weight
    # end-state scoring, no answer-leaking key cues, anti-aligned index windows.
    "v09": Profile(
        name="v09", physics_dt=0.002, action_quant=0.0, n_slots=12,
        k_values=(4, 6, 8), clearance=(0.00012, 0.00068),
        # Per-kind assembly budget/slack is implemented by horizon_v09; no
        # fixed 160-action or 920-action per-part/episode budget applies.
        steps_per_part=0, episodes_per_round=64, depth_patch=16,
        policy_state_dim=256, collars=True, held_out_families_per_round=2,
    ),
    "v08": Profile(
        name="v08",
        physics_dt=0.002,
        action_quant=0.0,
        n_slots=12,
        k_values=(4, 6, 8),
        # Tighter than v07; hardness also in dynamics stretch + blueprint length.
        # Hi 0.00055 stays below mid coarse midpoint 0.0005? mid is 0.0005 — keep hi < 0.0007.
        clearance=(0.00018, 0.00055),
        steps_per_part=160,
        episodes_per_round=64,
        depth_patch=16,
        policy_state_dim=256,
        collars=True,
        held_out_families_per_round=2,
    ),
}


def get(name: str | None = None) -> Profile:
    key = (name or os.environ.get("NIST_PROFILE") or "v05").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"unknown NIST_PROFILE {key!r}; expected one of {sorted(PROFILES)}")
    p = PROFILES[key]
    # Dev-only overrides for calibration sweeps. Release builds (reserved.json present) ignore them
    # so a miner cannot change physics timestep or action rounding via the environment.
    if name is None and not _release_build():
        dt = os.environ.get("NIST_PHYSICS_DT")
        if dt:
            p = replace(p, physics_dt=float(dt))
        q = os.environ.get("NIST_ACTION_QUANT")
        if q:
            p = replace(p, action_quant=float(q))
    return p


ACTIVE: Profile = get()


def quantize_action(a, step: float):
    """Snap each component of ``a`` (already clipped to [-1, 1]) to a multiple of ``step``."""
    import numpy as np

    if step <= 0.0:
        return a
    q = np.round(np.asarray(a, dtype=float) / step) * step
    return np.clip(q, -1.0, 1.0)
