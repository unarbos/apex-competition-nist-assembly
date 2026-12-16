# Post-v0.8.7 calibration: honest reference and RL achievability

## Honest privileged v0.8.7 built-image reference

Ten preselected public development rounds; 64 complete episodes per round. All 640 built-image episode scores, completion counts, terminal reasons and step-result records match the independently recorded source trajectories. No failed episode or round is excluded. No simulator state is mutated: all transitions use finite 5-D actions.

**The pooled score is 0.178336293; the ≥0.2 target was not met.**

| Public seed | Built-image score | Completed steps | Two-CPU wall (s) |
|---|---:|---:|---:|
| 7 | 0.190232360 | 169 | 146.057 |
| 19 | 0.178796517 | 154 | 141.346 |
| 31 | 0.168749883 | 145 | 142.493 |
| 43 | 0.184751930 | 158 | 136.835 |
| 59 | 0.187196903 | 162 | 139.146 |
| 71 | 0.159788566 | 135 | 142.844 |
| 83 | 0.180661146 | 155 | 141.148 |
| 97 | 0.176230169 | 152 | 140.443 |
| 109 | 0.183950456 | 161 | 140.741 |
| 127 | 0.173004999 | 152 | 139.790 |
| **Pooled** | **0.178336293** | **1543/7915** | max **146.057** |

Round mean 0.178336293; sample std 0.009232182. Episode-bootstrap 95% CI [0.171655199, 0.185202223]. Wall statistics describe per-round measurements; concurrent source recordings and PPO were also running, so this is a conservative local two-CPU timing, not a dedicated-host benchmark.

| Kind | Steps | Done (rate) | Done in order | Mean credit | Unfinished-step credit |
|---|---:|---:|---:|---:|---:|
| insert | 3140 | 848 (27.01%) | 848 | 0.247663 | 0.019570 |
| collar | 691 | 2 (0.29%) | 2 | 0.003069 | 0.001018 |
| twist | 160 | 6 (3.75%) | 6 | 0.032023 | 0.000000 |
| rework | 700 | 292 (41.71%) | 292 | 0.395007 | 0.035701 |
| screw | 244 | 18 (7.38%) | 18 | 0.062413 | 0.000000 |
| stack | 1396 | 14 (1.00%) | 14 | 0.010401 | 0.002123 |
| key | 1584 | 363 (22.92%) | 363 | 0.167672 | 0.000000 |

Zero invalid actions, helper attempts, private-mutator attempts and worker failures. The test-only replay wrapper is not a production interface, controller or miner artifact. Production transport, worker, finalization, validation, scorer and record writer remain in use. Recorded controllers, plans and traces remain outside the repository.

## v0.8.7 RL achievability

Independent 1,048,576-step stable-baselines3 PPO runs used the unchanged 320-D observation and five-dimensional action interface, public training seeds 1, 2, 3, 5, milestone-delta reward shaping, and curriculum from c1 to the full real tier mix. Neither run used BC samples. Final policy evaluation uses the fail-closed observation-only boundary on public seed 7 with all 64 episodes. Intervals are episode-bootstrap 95% intervals, 10,000 resamples, seed 20261117.

| Policy | Mean score | 95% CI | Completed steps | Difference from script |
|---|---:|---:|---:|---:|
| Pure student PPO | 0.000000000 | [0.000000000, 0.000000000] | 0 | -0.012327485 |
| Script-assisted residual PPO | 0.002824970 | [0.001561507, 0.004213527] | 0 | -0.009502515 |
| Observation-only script baseline | 0.012327485 | [0.008928208, 0.015936699] | 0 | — |

**Pure RL does not beat the script baseline on this complete public round.** Assisted residual PPO does not beat its script base. The assisted score is not a pure-student score: the policy adds a scaled learned residual to the observation-only script at every action. The privileged action-only reference is also not a student result.

The matched script baseline uses the same fail-closed float64 observation boundary as both PPO evaluations. An earlier direct-observation run measured 0.012929350; it is retained as a separate, non-matched measurement rather than silently substituted. Contact-sensitive trajectories can diverge under small observation-conversion differences.

The pure deterministic actor was exported as a single 320-to-5 ONNX, checked for numerical parity (maximum absolute error 2.98e-08), and run through the unchanged production player/referee in the v0.8.7 materialized OCI rootfs via PRoot. Its built-image score was 0.000000000, exactly matching all 64 source evaluation records; two-CPU wall was 135.406 seconds with zero worker failures. This run used no privileged test hook.

The separately exported residual actor is not a standalone assisted policy and was not scored alone as one. Training models, exported policies, demonstrations, controller code, action plans, traces and logs remain outside the repository.

The assisted process reached 1,048,576 training steps and saved its model, but its background time limit interrupted the first evaluation after 29 episodes. The table uses a separate deterministic 64-episode evaluation of that saved actor with the same observation-only script and residual scale. No additional training occurred. The incomplete evaluation and its episode scores are not pooled or included. The interrupted log did not serialize exact training-episode or last-20 score counts, so those optional diagnostics are omitted rather than inferred.
