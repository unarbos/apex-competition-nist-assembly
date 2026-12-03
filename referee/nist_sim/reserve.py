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
            live_ranges[name] = [lo - span * (factor - 1.0) * 0.35,
                                 lo + span * factor]
        result.update({"version": 3, "profile": "v09", "live_ranges": live_ranges,
                       "reserved_ranges": out})
    return result


if __name__ == "__main__":
    json.dump(reserved_from_secret(sys.argv[1]), sys.stdout)
