# NIST-Lite v0.9 "Assembly V": design (profile `v09`)

## Status and rollout

This is a **breaking difficulty change**, not a live release. The draft does not
publish images, change release workflows, or change the v0.8.7 image digest pins.
Any switch requires at least 24 hours' notice to Macrocosmos on issue #45.
v0.8.7 remains the released profile while this draft is evaluated. To preserve
that released default without modifying CI, the draft image still defaults to
`v08`; calibration selects `NIST_PROFILE=v09` explicitly. A reviewed activation
change must select the new profile in the release configuration at switch time.

## Goal

Reward policies that sense, identify and recover across episodes, rather than
replaying a successful layout or action schedule. v0.9 broadens physically valid
variation in both dynamics and procedural task structure while retaining the
existing exact observation contract, bounded action interface and scoring rules.

The actions-only privileged reference is an upper calibration reference, not a
student policy. Student, assisted/residual, scripted and privileged results are
reported separately. No public result asserts or infers how any submitted policy
was trained.

## Unchanged contract and safeguards

- Miner ONNX remains stateless `[B, 320] -> [B, 5]`, opset 17. The player retains
  its existing standard-operator and size validation.
- The 320-float observation layout is byte-for-byte the v0.8 layout. In particular,
  `last_action` is the clipped previous five-vector at full float32 precision.
  No action echo is quantized, dropped, remapped or repurposed.
- Private state is not added to observations. Hidden dynamics are available only
  through their ordinary physical effects on existing proprioception, wrist
  force/torque, noisy poses and task feedback.
- The referee harness never mutates simulator state on behalf of a policy.
  Privileged calibration reads state only for planning and emits ordinary bounded
  five-vectors; it cannot set qpos, velocities, targets, latches, events or scores.
- Completed-step scoring, physical tolerances, milestone weights, partial-credit
  caps, equal step weighting, final perturbation settling and lost-part rules
  remain unchanged. Difficulty is increased through the distribution, never by
  weakening success checks or increasing partial credit. The v0.9 horizon retains
  the public per-kind budget but removes the v0.8 920-action ceiling; see the
  fixed-per-episode formula below.
- Per-episode seeds and deterministic repeats remain. Referee/player timeouts and
  the two-CPU resource limit remain unchanged.

## 1. Broader domain and dynamics randomization

Profile `v09` extends the existing condition sampler rather than replacing it
with a fixed bank. Public development draws cover independently sampled and
seeded axes:

- contact friction and part mass;
- hole clearance and chamfer, with continuous geometry regeneration;
- actuator gain and response lag;
- joint damping and transmission backlash;
- board translation and yaw;
- pose-sensor noise, residual bias, dropout, latency and temporal drift.

Sampling remains joint and per episode; there is no canonical board, size, tool
response or noise level. The simulator regenerates physical models and derived
constants after dynamics changes. Every start and event configuration is subject
to collision, penetration, stability and finite-state checks. Invalid draws fail
closed through the existing reset handling rather than creating teleports,
penetrating parts or unphysical helpers.

### Interaction-identifiable hidden dynamics

Each episode draws a hidden dynamics signature combining actuator response,
contact/friction, damping and backlash parameters. No signature identifier or
numeric parameter is exposed in the observation. Policies can distinguish
conditions only through normal motion and contact/force feedback. Sensor
corruption is independently sampled so one sensor estimate is not a reliable
oracle for the hidden signature.

### Between-step events

The existing event stream additionally supports physically implemented changes
to actuator response, damping, backlash and sensor latency/drift alongside mass,
friction, gain and rebias events. Events fire at the existing seeded dependency
boundaries, not according to wall time or policy identity. Derived dynamics are
recomputed safely, including parked parts. Events do not place a part, latch a
step or award progress.

## 2. Cross-episode generalization

The procedural generator varies:

- assembly-graph topology, precedence and dependency waves;
- mixtures of insert, collar, twist, screw, stack, key and rework steps;
- geometry family, continuous dimensions and overall part/fixture scale;
- collision-checked loose starts, orientations and tray placement;
- board layout, yaw and clutter number, pose and dimensions.

Start-state variation excludes free pre-grasped or near-goal credit. Scale changes
regenerate both geometry and physical inertial properties; scoring tolerances do
not scale with the part. Existing observation capacity and graph maximum remain
unchanged. The public per-kind budget and slack factors also remain unchanged.

Some geometry families are restricted to the private reserved split. Public
sampling cannot emit those families, and public fixtures/tests do not enumerate
their identities, conditions or draw frequencies. Family information reaches
observations only through the existing noisy geometry channels.

### Fixed-per-episode horizon

For each v0.9 episode, sum the existing public `STEP_BUDGET_V08` entry for every
blueprint step. Add the existing `LYING_EXTRA` for each lying insert/rework and
`REWORK_EXTRA` for each rework step. Multiply that sum by the existing public
tier slack, truncate to an integer, and add `WAVE_EXTRA × (n_waves - 1)`. The
horizon is `max(400, result)`; unlike v0.8, it has no 920-action ceiling.

This is the smallest structural correction that retains the already-public
per-kind budget. The horizon is fixed at reset and depends only on the public
task/tier structure and publicly visible start flags. It does not depend on
secret-derived dynamics, geometry, observations, actions or score. Completion
predicates, physical tolerances, milestone caps and the scoring formula are not
changed. In particular, the unchanged done-time term uses `done_at / max_steps`,
so a longer horizon does not increase the reward for completing the same step at
the same action index. A bounded horizon remains mandatory; zero and random
policies still receive no completion credit, and idle actions cannot create new
milestones after the unchanged attempt/scoring gates have closed.

## 3. Reserved live conditions

`reserve.py` and the referee's `NIST_HELDOUT_SEED` build-secret mechanism remain
the boundary between public development and live conditions. Live-only sampled
regions are wider than the public development distribution and include the
reserved geometry families. The public repository contains only the reservation
mechanism, public development ranges and non-secret structural tests.

Secret-derived live expansion is intersected with explicit per-axis physical
bounds before sampling. Mass, friction, gains and noise remain positive; delays,
latency and backlash are nonnegative; probabilities stay in `[0,1]`; and
clearance/chamfer remain within their implemented geometric domains. A
256-secret regression checks every live interval and the final post-stretch
values of sampled episodes, not only the JSON ranges. Event-time friction and
gain multipliers retain their existing positive physical domains; event-time
backlash and sensor drift multipliers cannot exceed the same physical ceilings
used during initial sampling.

The actual reserved values, seeds, family selection and build entropy are not
committed, logged publicly or derivable from public fixtures. Public seeds remain
fully usable and repeatable in a development build; they do not reproduce the
live build's private draw.

## 4. Evaluation gates

Calibration uses both the public development distribution and a private live
realization generated from a random throwaway test secret. The real held-out
secret is never used. The same ten public seeds are preselected for both splits:
7, 19, 31, 43, 59, 71, 83, 97, 109 and 127, with 64 episodes per round. Public and
live results are reported separately; no round is selected by score. The
throwaway secret, realized ranges and action recordings remain private.

Live per-kind achievability probes explicitly stage prerequisites, then operate
the target only through ordinary bounded five-vector actions and run finalization
to the fixed per-episode horizon. Their completion rates are not full-board
reference scores. They test whether each task kind is physically achievable
without changing its success predicate, tolerances or milestone credit.

| Gate | Evidence |
|---|---|
| Zero and random | Exactly zero through built-image scoring |
| Determinism | Same-seed repeat records byte-identical |
| Runtime | Per-seed 64-episode wall on two CPUs, each <=600 s |
| Privileged reference | Honest actions-only, target >=0.15; no state mutation |
| Scripts | v0.8-style privileged script and matched observation-only script |
| Task breakdown | Completion and mean/partial credit per task kind |
| Comparison | Side-by-side public-development and live-split measurements |
| Earlier revealed policies | Private per-policy rescoring; public count/mean/max only |
| Real RL | At least 1,000,000 environment steps, pure and assisted reported separately |
| Student comparison | Same observation-only script, bootstrap 95% intervals, built-image ONNX |
| Leakage | Reserved-family/range isolation and no private observation channels |

A missed performance target is reported as a missed target. Physics, scoring,
tolerances or partial credit will not be eased to make a gate pass.

Generated controllers, action plans, demonstrations, models, trajectories,
evaluation logs and per-policy revealed-policy results stay outside the public
repository. Public reporting contains only suitable code, tests, documentation
and aggregate results.
