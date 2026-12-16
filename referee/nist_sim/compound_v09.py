"""v0.9 "Assembly V": cross-episode generalization on the Assembly IV contract.

Observation/action layout, scoring functions and physical completion predicates
are inherited unchanged from v0.8. Only condition/task generation and physical
dynamics responses differ. No hidden dynamics parameter is observable.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import conditions as C
from .compound_v08 import *  # unchanged 320-D/5-D contract and scorer
from .compound_v08 import (
    AssemblyIVEpisode,
    _assign_v08,
    _harden_noise_v08,
    _harden_starts_v08,
    _stretch_dynamics_v08,
    _draw_event_v08,
    _extend_pegs,
    _make_compound_graph_v08,
)
from .conditions import EpisodeConditions, slot_world_xy
from .reserve import PHYSICAL_RANGE_BOUNDS


DYN_LAG_V09 = (0.15, 0.70)  # first-order target response; 1.0 is old immediate target
DYN_DAMPING_V09 = (0.65, 1.75)
DYN_BACKLASH_V09 = (0.7, 2.0)
PUBLIC_SCALE_V09 = (0.80, 1.12)
PUBLIC_SIZE_SCALE_V09 = (0.92, 1.08)
PUBLIC_BOARD_XY_V09 = 0.040
PUBLIC_BOARD_YAW_V09 = 0.32


def _is_v09() -> bool:
    from . import profile as _profile
    return _profile.get().name == "v09"


def _scale_geometry_v09(rng: np.random.Generator, cond: EpisodeConditions) -> None:
    """Rescale geometry without changing absolute metric completion tolerances."""
    scale = float(rng.uniform(*PUBLIC_SCALE_V09))
    for slot in cond.slots:
        size, params = C._draw_slot_shape(rng, slot.shape)
        factor = float(rng.uniform(*PUBLIC_SIZE_SCALE_V09)) * scale
        slot.size = float(np.clip(size * factor, 0.0035, 0.017))
        slot.params = params
    for peg in cond.pegs:
        peg.offset_xy = (peg.offset_xy[0] * scale, peg.offset_xy[1] * scale)
        peg.height *= scale
        if rng.random() < 0.35:
            peg.yaw_err = float(rng.uniform(-math.pi, math.pi))
    for block in cond.clutter:
        block.offset_xy = (block.offset_xy[0] * scale, block.offset_xy[1] * scale)
        block.size_xy = (block.size_xy[0] * scale, block.size_xy[1] * scale)
        block.height *= scale
    # Validate slot bounds against the final board pose, not the old pose.
    cond.board_xy = (float(rng.uniform(-PUBLIC_BOARD_XY_V09, PUBLIC_BOARD_XY_V09)),
                     float(rng.uniform(-PUBLIC_BOARD_XY_V09, PUBLIC_BOARD_XY_V09)))
    cond.board_yaw = float(rng.uniform(-PUBLIC_BOARD_YAW_V09, PUBLIC_BOARD_YAW_V09))
    order = sorted(range(len(cond.slots)), key=lambda i: -cond.slots[i].outer_radius())
    for _ in range(C.LAYOUT_REDRAWS):
        if C._place_slots(rng, cond.slots, order) and all(
            abs(x) + slot.outer_radius() <= 0.135
            and abs(y) + slot.outer_radius() <= 0.135
            for slot in cond.slots
            for x, y in [slot_world_xy(cond.board_xy, cond.board_yaw, slot)]
        ):
            break
    else:
        raise RuntimeError("v09 could not place resized non-overlapping slots")


def _space_free_parts_v09(rng: np.random.Generator, cond: EpisodeConditions, spec) -> None:
    """Resample free starts jointly; slot-clearance alone does not prevent part overlap."""
    placed: list[tuple[float, float, float]] = []
    n_waves = max(1, int(spec.n_waves))

    def place(obj, radius: float, height: float | None = None, wave: int = 0,
              origin: tuple[float, float] = (0.0, 0.0)) -> None:
        candidates = []
        for _ in range(512):
            candidates.append(((float(rng.uniform(-0.145, 0.145)), float(rng.uniform(-0.11, 0.11))), 0))
        for _ in range(512):
            ring = int(rng.integers(0, n_waves))
            angle = float(rng.uniform(0, 2 * math.pi))
            candidates.append(((0.105 * math.cos(angle), 0.105 * math.sin(angle)), ring))
        for off, ring in candidates:
            if abs(off[0]) > 0.17 - radius or abs(off[1]) > 0.14 - radius or not within_board(*off, radius):
                continue
            if not C._start_clear(off[0], off[1], radius, cond.slots, 0.004):
                continue
            if any(math.hypot(off[0] - x, off[1] - y) < radius + r + 0.003 for x, y, r in placed):
                continue
            # Absolute board-frame position -> PegStart's slot-relative offset.
            # Collar and clutter offsets are already board-origin relative.
            obj.offset_xy = (off[0] - origin[0], off[1] - origin[1])
            # ``ring`` only diversifies candidate locations; task wave membership
            # and parked-body state remain those built by the graph generator.
            if height is not None:
                obj.height = height
            placed.append((off[0], off[1], radius))
            return
        raise RuntimeError("v09 could not place non-overlapping free parts")

    board_c, board_s = math.cos(cond.board_yaw), math.sin(cond.board_yaw)

    def within_board(x: float, y: float, radius: float) -> bool:
        wx = cond.board_xy[0] + board_c * x - board_s * y
        wy = cond.board_xy[1] + board_s * x + board_c * y
        return abs(wx) + radius < 0.179 and abs(wy) + radius < 0.179

    wrong_slots = {s.peg: s.wrong_slot for s in spec.steps if s.kind == "rework"}
    for i, peg in enumerate(cond.pegs):
        if i in wrong_slots:
            wrong_slot = cond.slots[wrong_slots[i]]
            placed.append((wrong_slot.x, wrong_slot.y, wrong_slot.outer_radius()))
            continue
        radius = math.hypot(peg.spec.outer_radius(), PEG_LEN / 2) if peg.start_type == "lying" else peg.spec.outer_radius()
        origin = (peg.spec.x, peg.spec.y) if peg.start_type != "grasped" else (0.0, 0.0)
        place(peg, radius, 0.0003 if peg.start_type != "tray" else None, spec.peg_wave[i], origin)
    for collar in spec.collars:
        place(collar, collar.r_out, wave=collar.wave)
    for block in cond.clutter:
        place(block, math.hypot(*block.size_xy))


def _stretch_dynamics_v09(rng: np.random.Generator, cond: EpisodeConditions) -> None:
    _stretch_dynamics_v08(rng, cond)
    cond.act_lag = float(rng.uniform(*DYN_LAG_V09))
    cond.damping_scale = float(rng.uniform(*DYN_DAMPING_V09))
    cond.backlash = min(PHYSICAL_RANGE_BOUNDS["backlash"][1],
                        cond.backlash * float(rng.uniform(*DYN_BACKLASH_V09)))
    cond.sensor_latency = int(rng.integers(0, 4))


def _draw_event_v09(rng: np.random.Generator) -> dict:
    if rng.random() < 0.65:
        return _draw_event_v08(rng)
    kind = str(rng.choice(("lag", "damping", "backlash", "sensor")))
    if kind == "lag":
        return dict(kind=kind, scale=float(rng.uniform(0.10, 0.85)))
    if kind == "damping":
        return dict(kind=kind, scale=float(rng.uniform(0.55, 2.1)))
    if kind == "backlash":
        return dict(kind=kind, scale=float(rng.uniform(0.35, 2.4)))
    return dict(kind=kind, steps=int(rng.integers(0, 5)), drift=float(rng.uniform(0.65, 1.8)))


def _harden_noise_v09(cond: EpisodeConditions) -> None:
    _harden_noise_v08(cond)
    # The v0.8 helper multiplies raw LHS samples; v0.9 ranges are already wider.
    # Keep only its tier invariant rather than shrinking the new axes again.
    cond.slot_bias_list = [(x / 0.85, y / 0.85) for x, y in cond.slot_bias_list]
    cond.clutter_bias_list = [(x / 0.85, y / 0.85) for x, y in cond.clutter_bias_list]
    cond.peg_bias_delta_list = [(x / 0.80, y / 0.80) for x, y in cond.peg_bias_delta_list]
    cond.glitch_rate /= 0.75
    cond.bias_drift /= 0.625


def compound_record_events_v09(events: list[dict]) -> list[dict]:
    """Allowlist public event kind/time and graph routing; never physical scales."""
    public = {
        "kind", "step", "peg", "key_step", "twist_step", "twist_dir", "edge",
        "edges", "dropped", "old", "active", "skipped", "reason",
    }
    return [{k: v for k, v in event.items() if k in public} for event in events]


def compound_record_task_v09(cs):
    return compound_record_task_v08(cs)


def _harden_starts_v09(cond: EpisodeConditions) -> None:
    _harden_starts_v08(cond)


def horizon_v09(cond: EpisodeConditions, spec) -> int:
    """Bound the public per-kind budget at 920 deterministic control steps.

    Only the public tier, task kinds, lying/rework flags and wave count enter this
    fixed-per-episode calculation. Secret-derived dynamics and geometry do not.
    """
    budget = 0
    for step in spec.steps:
        budget += STEP_BUDGET_V08[step.kind]
        if step.kind in ("insert", "rework") and cond.pegs[step.peg].start_type == "lying":
            budget += LYING_EXTRA
        if step.kind == "rework":
            budget += REWORK_EXTRA
    slack = TIER_CFG_V08[spec.tier]["slack"]
    return min(MAX_HORIZON_V08, max(400, int(slack * budget) + WAVE_EXTRA * max(0, spec.n_waves - 1)))


def _regenerate_layout_v09(
    rng: np.random.Generator, cond: EpisodeConditions, tier: str,
    base: EpisodeConditions | None = None,
) -> None:
    """Regenerate geometry and its dependent graph from an immutable base condition."""
    original = copy.deepcopy(cond if base is None else base)
    for _ in range(C.LAYOUT_REDRAWS):
        candidate = copy.deepcopy(original)
        try:
            _scale_geometry_v09(rng, candidate)
            _extend_pegs(rng, candidate, TIER_CFG_V08[tier]["extra_pegs"])
            _harden_starts_v09(candidate)
            spec = _make_compound_graph_v08(rng, candidate, tier)
            _space_free_parts_v09(rng, candidate, spec)
        except RuntimeError:
            continue
        spec.events = [(_draw_event_v09(rng) if rng.random() < 0.70 else ev) if ev is not None else None
                       for ev in spec.events]
        candidate.max_steps = horizon_v09(candidate, spec)
        candidate.compound = spec
        for field in candidate.__dataclass_fields__:
            setattr(cond, field, getattr(candidate, field))
        cond.compound = spec
        return
    raise RuntimeError("v09 could not construct a complete assembly layout")


def make_compound_v09(rng: np.random.Generator, cond: EpisodeConditions, tier: str):
    """Finalize every condition list before building its dependent assembly graph."""
    # Private construction metadata; EpisodeConditions.public() remains unchanged.
    _harden_noise_v09(cond)
    _harden_starts_v09(cond)
    _stretch_dynamics_v09(rng, cond)
    base = copy.deepcopy(cond)
    try:
        _regenerate_layout_v09(rng, cond, tier, base=base)
    except RuntimeError as error:
        if str(error) != "v09 could not construct a complete assembly layout":
            raise
        # Preserve the parent's public condition/task record and let construction
        # publish the normal deterministic zero-scored reset_failure for this episode.
        cond._v09_layout_exhausted = True
        cond._v09_base = base
        # The failure row must retain the ordinary record envelope even when no
        # valid physical layout exists. It is never constructed or scored.
        cond.compound = _make_compound_graph_v08(rng, cond, tier)
        cond.compound.events = [None] * len(cond.compound.steps)
        cond.max_steps = horizon_v09(cond, cond.compound)
        return cond.compound
    cond._v09_base = base
    return cond.compound

def sample_compound_v09(seed: int, episodes_per_stratum: int, split: str = "live"):
    ranges, conds = C.sample_episodes(seed, episodes_per_stratum, split)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x41333409, *C.build_salt()]))
    per = episodes_per_stratum
    for start in range(0, len(conds), per):
        tiers = _assign_v08(rng, len(conds[start:start + per]))
        for cond, tier in zip(conds[start:start + per], tiers):
            cond.layout_seed = int(rng.integers(0, 2**63))
            cond.compound = make_compound_v09(rng, cond, tier)
    return ranges, conds


class AssemblyVEpisode(AssemblyIVEpisode):
    """Assembly IV scoring/observations plus actuator and sensor response lag."""

    def __init__(self, cond: EpisodeConditions, rng: np.random.Generator):
        self._command_target = None
        self._filter_pending = False
        self._sensor_history = []
        self._sensor_snapshot_rng = np.random.default_rng(
            np.random.SeedSequence(entropy=0x56303953, spawn_key=(int(rng.integers(0, 2**63)),))
        )
        original = copy.deepcopy(cond)
        if getattr(original, "_v09_layout_exhausted", False):
            raise RuntimeError("v09 layout exhausted")
        layout_rng = np.random.default_rng(original.layout_seed)
        # Complete construction in a real base episode using an identical RNG copy.
        # The successful layout then resets normally with the actual physics stream.
        for attempt in range(3):
            settled = copy.deepcopy(original)
            if attempt:
                # Rebuild from the published layout's base pegs. Re-extending the
                # already-generated layout would change its pegs, graph and horizon.
                retry_base = getattr(original, "_v09_base", None)
                if retry_base is None:
                    # Unit-created legacy conditions have no private base; rebuild
                    # from their published pegs without extending them a second time.
                    retry_base = copy.deepcopy(original)
                _regenerate_layout_v09(
                    layout_rng, settled, original.compound.tier, base=retry_base
                )
            try:
                AssemblyIVEpisode(settled, copy.deepcopy(rng))
                break
            except RuntimeError:
                if attempt == 2:
                    raise
        super().__init__(settled, rng)
        self._command_target = self.target.copy()
        self.model.dof_damping[:4] *= float(getattr(self.c, "damping_scale", 1.0))
        self._base_damping = self.model.dof_damping.copy()
        self._sensor_latency = int(getattr(self.c, "sensor_latency", 0))
        self._lag = float(getattr(self.c, "act_lag", 1.0))
        initial = AssemblyIVEpisode.observe(self, self._sensor_snapshot_rng).astype(np.float64)
        self._sensor_history = [initial.copy() for _ in range(self._sensor_latency)]

    def _step_without_key_detent(self, action: np.ndarray, *, key_detent: bool = False) -> None:
        # Retain the inherited internal entry point for compatibility. v0.8's
        # public step invokes it directly, so v0.9 wraps that public step below.
        super()._step_without_key_detent(action, key_detent=key_detent)

    def _apply_ctrl(self) -> None:
        if self._command_target is None:
            self._command_target = self.target.copy()
        if getattr(self, "_filter_pending", False):
            # The base step has integrated the policy command by this point, but
            # has not advanced physics. Filter that desired target from the
            # previous actuator state, not from the new command itself.
            self._command_target += self._lag * (self.target - self._command_target)
            self._filter_pending = False
        filtered = self._command_target.copy()
        desired = self.target.copy()
        self.target = filtered
        super()._apply_ctrl()
        self.target = desired

    def step(self, action: np.ndarray) -> None:
        if self.done:
            return
        self._filter_pending = True
        before = self.steps
        super().step(action)
        # Keep the filtered target in ctrl for sensors and the next physics step.
        # self.target retains the unfiltered integration base used by inherited code.
        if self._sensor_latency and self.steps > before:
            current = AssemblyIVEpisode.observe(self, self._sensor_snapshot_rng).astype(np.float64)
            self._sensor_history.append(current)
            if len(self._sensor_history) > self._sensor_latency:
                self._sensor_history.pop(0)

    def _fire_event(self, ev: dict) -> None:
        kind = ev["kind"]
        if kind == "lag":
            self._lag = float(ev["scale"])
        elif kind == "damping":
            self.model.dof_damping[:4] = self._base_damping[:4] * float(ev["scale"])
        elif kind == "backlash":
            upper = PHYSICAL_RANGE_BOUNDS["backlash"][1]
            self._backlash = min(upper, max(0.0, self._backlash * float(ev["scale"])))
        elif kind == "sensor":
            self._sensor_latency = int(np.clip(ev["steps"], 0, 4))
            upper = PHYSICAL_RANGE_BOUNDS["bias_drift"][1]
            self._bias_drift = min(upper, max(0.0, self._bias_drift * float(ev["drift"])))
            current = AssemblyIVEpisode.observe(self, self._sensor_snapshot_rng).astype(np.float64)
            self._sensor_history = [current.copy() for _ in range(self._sensor_latency)]
        else:
            super()._fire_event(ev)
            return
        self.events_fired.append(dict(ev, step=self.steps))

    def observe(self, noise_rng: np.random.Generator) -> np.ndarray:
        current = AssemblyIVEpisode.observe(self, noise_rng).astype(np.float64)
        # Latency advances only on real action steps. Repeated observation calls
        # must not drain stale physical feedback or mutate the sensor queue.
        delayed = self._sensor_history[0].copy() if self._sensor_latency else current.copy()
        # Delay only physical feedback. Full-precision action echo and public
        # task bookkeeping remain current and no hidden state is substituted.
        delayed[16:21] = current[16:21]
        delayed[184:] = current[184:]
        return delayed.astype(np.float32)


OBS_DIM_V09 = OBS_DIM_V08
STEP_KINDS_V09 = STEP_KINDS_V08
sample_compound = sample_compound_v09
compound_score = compound_score_v08
step_results = step_results_v08
