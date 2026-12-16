# NIST-Lite v0.9.2 — Assembly V actuator-lag fix

## Fix

v0.9.2 makes the `act_lag` response-filter state persist across policy steps and
applies it to each integrated policy command before physics. Previously, the
filter restarted from the new unfiltered command after every step, so policy
commands passed through immediately and only between-step event target jumps
were smoothed. This addresses the Macrocosmos note on issue #45.

Each policy action now advances the filtered target once from its previous state:

`filtered += act_lag * (desired - filtered)`

The unfiltered target remains the integration base for inherited commands and
disturbance deltas. The filtered target is applied to all physics substeps for
that action. A regression with `act_lag=0.15` verifies a policy step command
reaches 15% of its increment on the first action and 27.75% after a second zero
action; it fails on the unpatched implementation.

This is a **scoring-physics change**. Scores from earlier releases are not
directly comparable. Zero and random policies still score exactly **0.0**.

The stateless ONNX contract is unchanged: **`[B,320]` → `[B,5]`**, accepted
opsets 13–21, full-precision action echo, `nist_lite_record/4`, and the existing
response envelope. Completion predicates, milestone weights, the bounded
horizon, and legacy profile behavior are unchanged.

## Validation

The focused policy-command regression and existing lag/sensor tests pass, as do
the v0.9/v0.9.1 regression suites and the full repository suite. Repeated
built-image zero-policy results and episode histories are byte-identical.
Built-image zero and random runs complete all 64 episodes on CPUs `0,1` with
exact zero scores and wall times below 600 seconds. Exact wall measurements,
full-suite results, and final CI status are reported in the pull request.

Image pins remain at v0.9.1 until the approved release run repins them. No tag,
release, or digest-pin change is included in this fix PR. Any switch requires at
least 24 hours' notice to Macrocosmos on issue #45.
