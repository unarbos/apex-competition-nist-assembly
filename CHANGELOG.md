# Changelog

## 0.9.2 — 2026-12-16

- Make the `act_lag` response-filter state persist across policy steps and apply
  it to each integrated policy command before physics, addressing the
  Macrocosmos note on issue #45. Previously, the filter restarted from each new
  unfiltered command and only smoothed between-step event target jumps.
- This changes Assembly V scoring physics; scores from earlier releases are not
  directly comparable. Zero and random policies still score exactly 0.0.
- Preserve the `[B,320]` to `[B,5]` stateless ONNX contract, scoring predicates,
  horizon, observation layout, and legacy profile behavior.
- Keep the v0.9.1 image digests pinned until the approved release run repins them.

## 0.9.1 — 2026-12-14

- Restore the deterministic 920-action ceiling to the Assembly V per-kind horizon;
  no wall-clock-dependent episode or scoring cut is introduced.
- Normalize the Assembly V done-time bonus with the same capped horizon, and leave
  legacy profile scoring unchanged.
- Set `NIST_PROFILE=v09` before reserved-range generation in the referee image.
  CI now builds with a public dummy secret and asserts only version 3/profile v09
  metadata, then builds the normal image without that secret.
- Rebuild reset retries from their saved original base layout. Constructor and
  layout-exhaustion failures produce deterministic zero-scored `reset_failure` rows.
- Apply actuator-response filtering to physics and use a per-episode seeded stream
  for delayed-sensor snapshots rather than resetting the noise RNG every step.
- Preserve `[B,320]` to `[B,5]`, `nist_lite_record/4`, the response envelope, and
  accepted ONNX opsets 13–21. Opset 17 is not a requirement.

## 0.9.0 — 2026-12-09

- Add Assembly V (`v09`) with broader physical and sensor randomization,
  procedural geometry/start/layout variation, and additional mid-episode
  actuator, damping, backlash, and sensor-response changes.
- Derive wider private live regions and reserved regions from the existing
  referee build secret; held-out geometry families remain absent from public
  development draws. Bound secret-derived ranges, sampled values, and event-time
  backlash/drift multipliers to explicit physical domains.
- Preserve the `[B,320]` to `[B,5]` stateless ONNX contract, exact observation
  layout, full-precision action echo, v0.8 scoring/completion predicates and
  referee/player timeouts. Retain the public per-kind budget, slack and
  lying/rework/wave allowances while removing the v0.8 920-action ceiling;
  each v0.9 horizon is fixed at reset from public blueprint/tier structure.
- Make Assembly V (`v09`) the referee image/default profile. Assembly IV (`v08`),
  Assembly III (`v07`), and Assembly II (`v06`) remain selectable for A/B.
- Breaking task distribution and horizon change: a new submission is recommended.
  The stateless ONNX contract remains `[B,320]` to `[B,5]`, with the accepted
  opset 13–21 range and full-precision action echo unchanged.
- Five earlier-policy aggregate rescored mean/max: v0.8.7 0.115600/0.120478;
  v0.9 0.085409/0.099202. These are measured scores, not claims about training.
- Image pins remain at v0.9.0 until repinned by the approved release run. Any
  switch requires at least 24 hours' notice to Macrocosmos on issue #45.

## 0.8.7 — 2026-11-30

- Restore the v0.8.5 full-precision `last_action` observation echo. Observations
  remain float32 `[B, 320]`; applied-action clipping, the five-dimensional action
  space, physics, and action-delay handling are unchanged.
- Refresh rather than fail a worker's stall deadline when an expired-deadline
  retry receives new bytes for an incomplete frame.
- Measure the rework re-lift milestone from the physically seated height rather
  than the temporary reset-placement height. Step weights and other scoring
  rules are unchanged.
- Replace the v0.8.6 quantization regression with full-precision echo and
  transport-progress/rework-baseline regressions. Workflow files and released
  image digest pins remain unchanged.

## 0.8.6 — 2026-11-30

- Quantize `last_action` to a step of 1e-3 in observations after the existing
  clipping and optional profile quantization, for observation-consistency hardening.
  Local observations and the referee's 1e-6 rounding preserve the same 1e-3 grid.
  The applied command, delay buffer, action metric, physics, and profile
  `action_quant` settings are unchanged.
- Add live-v08 and base-Episode regressions for sub-quantum observation identity,
  full-quantum distinction, clipping, referee-rounding parity, and unchanged command
  handling. Released image digest pins remain unchanged.

## 0.8.5 — 2026-11-27

- Read complete pending worker frames before applying the transport stall timeout,
  preventing parent decode time from being counted against a mid-send worker.
- Start intentionally mis-seated rework pegs above incompatible wrong-hole walls
  instead of penetrating them; extraction, seating, and fallback validation remain
  unchanged.
- Add a 384-board reset-penetration regression and exact-zero/deterministic-record
  checks for zero and random policies. Scoring, observation/action contracts,
  milestone weights, task rules, the 920-action horizon, resources, and released
  image digest pins remain unchanged.

## 0.8.4 — 2026-11-24

- Accept the legitimate `done_at: -1` sentinel after a physical misseat, tied to
  the event's public peg identity. Preserve valid summary rows byte-for-byte and
  contain an invalid episode row to its own
  deterministic `worker_failure` zero instead of discarding its worker siblings.
  Missing, duplicate, or misordered row identities and invalid summary envelopes
  still fail the whole worker slice.
- Drain a worker's complete final frame through EOF after child exit, retaining
  malformed/truncated-frame failure handling. Restore send-to-all-then-receive
  observation/action scheduling while preserving deterministic batch ordering,
  pending-action delivery, and worker-death lockstep.
- Remove v0.8's synthetic key-detent path without reverting genuine wrist-yaw
  torque. Preserve collar and stack flags in key pegs' shared observation channel.
- Document the generator's 20-step structural maximum, the 0.312 reachable
  partial-credit maximum under the unchanged nominal 0.36 clamp, the first-12-step
  detailed blueprint encoding, and the 920-action horizon. Observation/action
  contracts, milestone weights, task rules, scoring, resources, and released
  image digest pins remain unchanged.

## 0.8.3 — 2026-11-23

- Contain episode-construction failures in referee workers. A failed reset
  produces a deterministic zero with `reset_failure` / `failure_reason` in its
  public record and stays in the fixed 64-episode scoring denominator; other
  episodes continue normally.
- Close child pipe endpoints in the parent after forking and close inherited
  parent endpoints in each child before the next fork. Poll pipe readability
  and child liveness instead of blocking indefinitely, recover from EOF or
  malformed frames, and produce complete deterministic `worker_failure` zero
  records for a failed worker's slice while preserving already-contained reset
  failures. Resynchronize surviving workers after a partial action delivery.
  Reject invalid or non-JSON summary payloads before aggregation. Live episode
  construction and simulation have no additional wall-clock scoring cutoff;
  only a partial live frame or a backpressured send with no transport progress
  for five seconds is contained as a worker failure. Workers that die before
  the next fork can be collected while peers are still constructing episodes;
  a failed readiness launch explicitly terminates and reaps every started worker.
- Exempt a claimed stack's carrier peg from its finalization impulse only when
  `seated_now` is true; a merely in-hole carrier still receives its kick. Keep
  every kick-angle draw unchanged, including ordinary collars' 0.63 m/s kicks.
- Add forced-reset, repeated-record, dead-worker, malformed-frame,
  action-delivery recovery, and non-upright-carrier regressions. Keep
  observation/action contracts, task rules, partial-credit
  scoring, horizon, resources, and released image digest pins unchanged.

## 0.8.2 — 2026-11-21

- Retain credit for a stack ring that was mated in play and remains physically
  seated and undisturbed after final settling. Never-mated, displaced,
  knocked-off, and gripped rings score zero.
- Skip the carrier peg's finalization impulse only for a claimed, physically
  valid mated stack. Continue drawing its kick angle so unrelated random streams
  and impulses remain unchanged. Unmated rings and unrelated pegs retain their
  impulses; finalization still measures the settled pose and never re-pins.
- Orient mated rings to support each carrier peg at its measured slot yaw.
- Restore non-penetrating reset validation around intentional rework contacts,
  including clutter and active rings. Validate active-ring starts on rework-free
  boards too. Validate fallback starts before an episode is returned, preventing
  embedded parts from becoming settling projectiles.
- Add coverage for all 69 unparked stacks across four kick seeds, explicit
  support cases and board 42 without a kick, invalid claims, and fallback resets.
- Keep the `v08` profile, `[B,320]` observation, five-dimensional action,
  0.36 partial-credit cap, milestone weights, 920-action horizon, physical
  scoring tolerances, and released image digest pins unchanged.

## 0.8.1 — Scoring fixes

- Preserve completed-key credit from its physical completion latch and precision.
- Reject dependent-step re-lift farming and enforce the result metadata envelope.
- Verify final collar and stack poses without re-pinning during final settling.
- Require sustained bilateral grasp evidence for fractional lift credit.
