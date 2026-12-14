# NIST-Lite v0.9.1 — Assembly V fix release

## Fixes

v0.9.1 restores the deterministic 920-action ceiling to Assembly V's existing
public per-kind budget, tier slack, and lying/rework/wave allowances. The horizon
remains fixed at reset and never depends on wall time. The done-time bonus uses
the same capped normalization, so lengthening a horizon cannot increase reward
for the same completion step.

The referee image now selects profile `v09` before generating its optional
version-3 reserved live-range metadata. CI builds with a public dummy secret and
checks only that the generated profile is `v09` and the format version is `3`.
It never prints range values or uses the real held-out secret.

Reset retries rebuild from the original layout conditions. Exhausted layout
sampling is contained as a deterministic zero-scored `reset_failure` episode
instead of losing the round. Actuator-response filtering now affects physics,
and delayed-sensor noise uses one deterministic stream per episode rather than
a newly reset RNG every step.

The stateless ONNX contract is unchanged: **`[B,320]` → `[B,5]`**, accepted
opsets 13–21, full-precision action echo, `nist_lite_record/4`, and the existing
response envelope. Opset 17 is not a requirement; opset 18 policies remain
supported. Legacy profile scoring is unchanged.

## Validation

The runtime gate uses a 2.61M-parameter, 10.5 MB opset-18 ONNX MLP through the
built image and real player HTTP path on two idle CPUs. Zero, random, and
byte-identical repeated-round checks use the same built image. Exact-path and
two-worker integration tests cover layout exhaustion and reset retries.

Matched public-seed observation-only scripted calibration covers 64 episodes.
v0.9.0 and v0.9.1 both score **0.005211970390080062** (delta **0.0**; paired
95% CI **[0.0, 0.0]**; **0** changed episodes). This is a limited public
regression check, not privileged-reference or private-policy evidence.

The uncached dummy-secret Docker build passes and exposes only `3 v09`; the
normal no-secret build contains no reserved metadata. Image wall measurements,
full-suite results, and final built-image gates are reported in the pull request.

Image pins remain at v0.9.0 until the approved release run repins them. No tag,
release, or digest-pin change is included in this fix PR. Any switch requires at
least 24 hours' notice to Macrocosmos on issue #45.
