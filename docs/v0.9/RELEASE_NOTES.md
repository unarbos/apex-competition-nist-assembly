# NIST-Lite v0.9.0 — Assembly V

## Breaking task update

Assembly V broadens physical and sensor randomization, procedural geometry and
start layouts, board pose, task mixtures, and mid-episode dynamics changes. It
replaces the former 920-action ceiling with a public per-kind budget, tier slack,
and lying/rework/wave allowances. Each horizon is fixed at reset from public
blueprint/tier structure.

Completion predicates, physical tolerances, scoring, milestone weights, partial
credit caps, final perturbation checks, and per-attempt controller caps are
unchanged. The referee image defaults to `NIST_PROFILE=v09`; `v08`, `v07`, and
`v06` remain selectable for A/B and regression.

**A new submission is recommended.** The task distribution and horizon change,
so earlier scores are not comparable. The stateless ONNX contract is unchanged:
**`[B,320]` → `[B,5]`**, opset 17, with full-precision action echo.

## Final validation

| Gate | Aggregate result |
|---|---|
| Privileged live reference | 0.223879 mean, 95% CI [0.213532, 0.234208]; 640 episodes |
| Built-image zero | 640/640 exact zero |
| Built-image production random ONNX | 64/64 exact zero |
| Same-seed determinism | Result and episode-history hashes match |
| Full-size two-CPU wall | 358.37 seconds for 64 full-length episodes |
| Expanded red-team | 32/32 exact zero |
| Exact production replay | 640 public + 640 live episodes match direct results |

The privileged reference is calibration evidence, not a general stateless policy
or a claim about how any policy was trained.

## Earlier-policy aggregate rescore

| Count | v0.8.7 mean | v0.8.7 max | v0.9 mean | v0.9 max |
|---:|---:|---:|---:|---:|
| 5 | 0.115600 | 0.120478 | 0.085409 | 0.099202 |

Only aggregates are published. Identifying details and model files remain
private. These are measured scores only, with no claim about training.

Image pins remain at v0.8.7 until the approved release run repins them. Any
switch requires at least 24 hours' notice to Macrocosmos on issue #45.
