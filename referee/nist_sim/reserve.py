"""Build-time helper: derive reserved sub-ranges from a build secret.

    python -m nist_sim.reserve <secret> > nist_sim/reserved.json
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from .conditions import active_ranges
from . import profile as _profile


# Hard physical domains for secret-expanded live sampling. These are not task
# tolerances: they prevent invalid MuJoCo parameters and keep geometry/sensor
# controls inside the domains implemented by the simulator. In particular, the
# clearance lower bound remains above the 0.02 mm soft-contact width, backlash
# stays below one Cartesian command increment (4 mm), and chamfer uses the
# modeled [0, 1.15] entry-funnel domain.
PHYSICAL_RANGE_BOUNDS = {
    "clearance": (0.00010, 0.00068),
    "friction": (0.15, 2.5),
    "peg_mass": (0.003, 0.12),
    "gain_scale": (0.25, 2.2),
    "obs_noise": (0.00025, 0.006),
    "obs_noise_rad": (0.003, 0.12),
    "dropout_prob": (0.0, 0.5),
    "act_delay": (0.0, 4.0),
    "disturbance": (0.0, 1.0),
    "pose_bias_xy": (0.0, 0.025),
    "pose_bias_yaw": (0.0, 0.50),
    "peg_bias_delta": (0.0, 0.025),
    "bias_drift": (0.0, 0.00015),
    "backlash": (0.0, 0.0008),
    "chamfer": (0.25, 1.15),
}


def bound_live_range(name: str, lo: float, hi: float) -> list[float]:
    """Clip a proposed live interval to its implemented physical domain."""
    if name not in PHYSICAL_RANGE_BOUNDS:
        raise KeyError(f"no physical bounds declared for live axis {name!r}")
    lower, upper = PHYSICAL_RANGE_BOUNDS[name]
    bounded = [max(lower, min(upper, float(lo))),
               max(lower, min(upper, float(hi)))]
    if not all(np.isfinite([lo, hi])) or lo > hi:
        raise ValueError(f"invalid live range for {name!r}: {lo!r}, {hi!r}")
    if not np.isfinite(bounded).all() or bounded[0] > bounded[1]:
        raise ValueError(f"physical bounds cannot contain live range for {name!r}")
    public_lo, public_hi = active_ranges()[name]
    if bounded[0] > public_lo or bounded[1] < public_hi:
        raise ValueError(f"live range does not contain public range for {name!r}")
    return bounded


def reserved_from_secret(secret: str, n_axes: int = 2, width: float = 0.15) -> dict:
    seed = int.from_bytes(hashlib.sha256(secret.strip().encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    ranges = active_ranges()
    axes = sorted(rng.choice(sorted(ranges), size=n_axes, replace=False).tolist())
    out = {}
    for name in axes:
        lo, hi = ranges[name]
        span = hi - lo
        a = lo + float(rng.uniform(0.05, 0.95 - width)) * span
        out[name] = [round(a, 7), round(a + width * span, 7)]
    # Independent per-build salt for the round RNG (different hash domain from the ranges).
    salt = int.from_bytes(hashlib.sha256(b"nist-round-salt:" + secret.strip().encode()).digest()[:8], "little")
    result = {"version": 2, "ranges": out, "salt": salt}
    if _profile.get().name == "v09":
        # Secret-derived bounds make the live region wider than public training.
        # Both this mapping and its realization remain in the private referee build.
        live_ranges = {}
        for name, (lo, hi) in ranges.items():
            span = hi - lo
            factor = float(rng.uniform(1.15, 1.55))
            live_ranges[name] = bound_live_range(
                name, lo - span * (factor - 1.0) * 0.35, lo + span * factor
            )
        result.update({"version": 3, "profile": "v09", "live_ranges": live_ranges,
                       "reserved_ranges": out})
    return result


if __name__ == "__main__":
    json.dump(reserved_from_secret(sys.argv[1]), sys.stdout)
