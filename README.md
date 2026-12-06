# NIST Assembly (NIST-Lite): an Apex competition

Train a policy that drives a 2-finger gripper through **multi-peg sequential assembly**
on a full NIST Assembly Task Board #1–style peg board in simulation. Credit is dense
partial credit per peg (not binary all-or-nothing), so ranking stays open under the
platform’s 1% takeover rule. Submit the policy as an ONNX file.

> **DRAFT — breaking, not released:** version **v0.9.0** ("Assembly V", profile `v09`) broadens
> physical/sensor randomization and varies geometry, start layouts, board pose, and graph mixtures
> across episodes. The interface remains **`[B, 320]` → `[B, 5]`**, stateless, with the exact v0.8
> layout and full-precision action echo. Scoring, physical tolerances and timeouts are
> unchanged. The public per-kind budget is retained, but v0.9 replaces the 920-action
> ceiling with a documented fixed-per-episode horizon based on the blueprint and tier.
> Scores are not comparable with v0.8.x or earlier.
>
> The released image digests remain v0.8.7 placeholders; this draft does not publish images.
> Any switch requires **at least 24 hours' notice to Macrocosmos on issue #45**. See
> [docs/v0.9/DESIGN.md](docs/v0.9/DESIGN.md) for the design and validation status. Historical
> Assembly IV documentation remains in [docs/v0.8/DESIGN.md](docs/v0.8/DESIGN.md).

## Relation to AlphaNIST

AlphaNIST (Zhang et al., NVIDIA + UW, [arXiv 2610.13354](https://arxiv.org/abs/2610.13354))
trains one PPO policy in Isaac Lab over all 20 ATB-1 tasks (pegs, rods, gears, connectors,
nut threading) with a binary success reward (part within 1 mm), a cached reset bank,
success-guided Beta sampling, point-cloud observations, a 7-DoF Franka at 25 Hz, and up
to 256K GPU envs; 98.2% training success, and 84% on 10-pair sequences with no prescribed
order. All of it is in simulation.

Ours is much smaller: **CPU MuJoCo**, peg family only (no gears, connectors, or threads),
primitive geometry, a **4-DoF Cartesian gripper** instead of a Franka arm, **partial /
biased state observations** (not exact poses, not point clouds), at most **6 pegs**, and
**partial-credit scoring** instead of a single terminal reward (needed for a ranked
competition). We borrow the board, the 1 mm success criterion, the 25 Hz control, the
diverse start states, and free-order multi-part episodes. Neither project is real-robot
evidence.

**Meant to reward learning.** v0.6 follows a Macrocosmos request for more randomness and a
very high ceiling. The tasks are compound, so a fixed insert-only controller tops out at about
0.20, and our privileged solver scores 0.41 overall and 0.24 on the hardest tier. On v0.5.0, well-tuned hand-coded controllers reached about
0.92, above our privileged solver. v0.5.1 makes the observation harder to trust:
peg/slot channels carry per-episode pose-estimate offsets of 5–11.5 mm and several degrees
(independent per slot, clutter block and peg), plus drift, noise, glitch bursts and dropout,
and there is no fixed board layout or shape list to hard-code against. Wrist
force/torque is provided so contact-driven search can adapt. Some cross-section
families are held out of live rounds. See [CALIBRATION.md](CALIBRATION.md).

## The task (draft v0.9.0 Assembly V)

- **Blueprint:** random dependency graph of inserts, collars, twists, screws, stacks, keys and
  reworks (up to 20 steps). Waves, mid-episode physics events, and dynamics stretch
  (mass / friction / gain / latency) require online system ID and planning.
- **Scoring:** equal weight per step. Completed credit requires a physically verified end
  state that survives a perturbation settle, scaled by precision. Unfinished insert, rework,
  collar, and stack steps use a nominal numeric clamp of 0.36: 0.12 for a real
  grasp/lift, plus 0.06 each for held transport toward the hole, held insertion,
  near-target alignment, and stable release through the settle. The producers'
  transport and insertion gains limit the actual reachable maximum to 0.312. Unfinished
  key, twist, and screw steps earn no generic insertion partial credit. Transport and
  insertion use bounded best-so-far physical evidence and require their predecessors, a closed
  contacting grasp, and real part motion. The lift component includes bounded credit for a
  bilateral finger grasp that raises the part 4–8 mm above its settled height for eight
  consecutive control frames. Sub-mm contact jitter, palm pushes, unilateral contact, and brief
  spikes earn none. Wrist proximity, released/falling parts,
  oscillation, contact alone, reset-only states, and passive end poses earn nothing; no grasped
  or near-hole starts are used in v0.8. A ring mated in play and left undisturbed
  keeps credit; never-mated, displaced, knocked-off, and gripped rings score zero.
  Ceiling 1.0 is effectively unreachable.
- **Keys:** absolute yaw hidden; no closeness / detent / pulse. Windows are anti-aligned from
  slot symmetries (no natural-seat freebie). Leave/reenter arming is mandatory (no D-flat
  auto-arm).
- **Observation:** `[B, 320]` → `[B, 5]` at 25 Hz. Last 32 dims encode the published blueprint;
  detailed kind/peg/blocked/done entries cover only the first 12 steps. Later steps have no
  additional per-step entries; remaining channels carry graph-wide aggregates, active-key index,
  horizon fraction, and lost-part count.
- **Horizon:** existing per-kind budgets, lying/rework extras, tier slack and wave allowance,
  fixed at reset with no 920-action ceiling. It depends only on the public blueprint/tier
  and start flags, not secret-derived dynamics or geometry. The same step completed at the
  same action index earns no extra credit from a longer horizon.

### Historical: v0.7.5 Assembly III

- **Board:** one MuJoCo board per episode with 8 peg slots. Every episode draws its own
  layout: slot positions, slot yaw, and a cross-section per slot from continuous families
  (round, rectangle/square, regular 5/6/8-gon, D-flat; inscribed size 4–16 mm). The board pose
  is jittered, and held-out families appear only on the reserved split. Radial clearance is
  still drawn from the v0.5 range (0.25–0.8 mm); the v07 profile clearance field is not wired.
- **Parts:** 3–6 pegs by stratum, plus up to 1 extra on c4 (at most 8). Pegs start loose
  upright, lying, in a tray, near their hole, or (at most one) pre-grasped. There are 0–3
  clutter blocks.
- **Steps:**
  - **insert** puts a peg into its matching slot.
  - **collar** drops a ring (inner clearance 0.6–1.2 mm) over a peg that is already seated,
    so the ring rests on the slot block.
  - **twist** turns a seated round peg by a random angle in a given direction.
  - **screw** (v0.7): press-gated multi-turn twist; yaw only counts while pressing the peg.
  - **stack** (v0.7): ring that must rest on the *peg top*, not the block.
  - **key** (v0.7): seated peg must hold a yaw window; after press-probe obs carries a noisy
    closeness cue + retarget pulse (+ wrist detent while pressing in-window); never
    co-assigned with twist/screw on the same peg.
  - **rework** (v0.7): peg starts shallow in a wrong slot; extract, then insert for real.
- **Precedence / waves:** DAG edges as in v0.6; waves 1–2 (c4 at most 2). Parts that haven't
  arrived are off the board and zeroed in the observation.
- **Between-subtask changes:** friction / gain / mass / delay / re-bias / shove, plus v0.7
  `swap_bias`.
- **Tiers** (~40/45/10/5% c1–c4): hardness is in keys / stacks / rework / screws, not wave count.
- **Horizon:** per-step budgets × tier slack, hard-capped at 920 control steps. No referee
  wall-clock episode or round cut — scores are load-invariant.
- **Score:** weights insert/collar/twist 0.04, screw 0.10, rework 1.10, stack 1.20, key 6.00.
  Rubric otherwise as v0.6 (done = 0.70 + 0.30·time; unfinished ≤ 0.30; OOO keys = 0).
  Insert latch keeps insert credit after deliberate pull-out (low weight; misseat still clears).
- **Round size:** 8 strata × 8 = 64 episodes (fixture). Timeout 1800 s.

## Policy interface

One ONNX file (opset 13–21, standard operators only, a single self-contained file, ≤ 50 MB):

| | shape | contents |
|---|---|---|
| input | `[B, 320]` float32 (v0.9; width must match) | See layout below |
| output | `[B, 5]` float32 in [−1, 1] | `dx, dy, dz` (±4 mm/step), `dyaw` (±0.08 rad/step), gripper (+1 open, −1 close) |

The player requires a dynamic batch dimension and a 320-wide input; legacy 288/184-wide policies
are not compatible with the draft v0.9 interface.

### Observation layout (`OBS_DIM = 288`)

1. **Proprio (16):** hand `(x,y,z)` relative to board origin ×10; `sin/cos` yaw; hand
   velocity (3); finger gap ×50; **wrist force (3)**, **wrist torque (3)**, pad force (1).
2. **Last action (5).** The previous clipped action is echoed at full float32 precision.
3. **Peg table (8 × 17 = 136):** for each of 8 slot rows (inactive rows and parts that haven't
   arrived are zeros): presence; **biased/noisy** peg pose relative to the **biased** slot
   estimate ×10 (3) + quaternion (4); **biased** slot-yaw estimate as `sin, cos` (2); outer
   (circumscribed) size ×50 (1); a zero (1); inscribed size ×50 (1); biased slot position
   relative to board ×10 (3); seated flag. No shape label, and exact poses are never given.
4. **Clutter table (3 × 9 = 27):** presence; biased pose relative to board ×10 (3) +
   quaternion (4); size ×50.
5. **Task table (8 × 6 = 48), one row per peg slot:** insert done, insert blocked, twist
   direction (±1, 0 = no twist), twist progress (0–1), twist blocked, has-collar flag.
   **v0.7:** screw uses twist channels with direction ±2; late-reveal steps zero those
   channels until the gated prerequisite finishes; stack sets the collar-flag channel to 2.
   **v0.7.5:** absolute key yaw is **not** published. After reveal + press-probe: feat 2 =
   retarget/disarm pulse, feat 3 = coarse noisy unsigned closeness, feat 5 = `key_tol × 10`
   when free; inactive keys report blocked=1. Wrist yaw-torque gets a noisy detent in-window.
6. **Collar table (4 × 13 = 52):** presence (0 until it arrives); noisy collar position
   relative to the biased target-slot estimate ×10 (3) + quaternion (4); inner and outer
   radius ×100 (2); target peg row / 8; done; blocked.
   **v0.7:** presence = 2 marks a stack ring (seats on the peg top, not the block).
7. **Globals (4):** elapsed fraction of the horizon, fraction of steps done, fraction of waves
   arrived, number of steps / 16.

The batch dimension must be dynamic. Each control step is one call covering every episode
still running, with an 80 ms live deadline per call (schema allows up to 2000 ms). A
non-finite or wrong-shaped action ends that episode; done steps keep their credit. A call
that errors or misses the deadline ends every episode still running the same way.

## Iterate locally

```bash
pip install numpy==2.5.4 mujoco==3.16.0 onnx==1.23.2 onnxruntime==1.31.0
python tools/make_policies.py                       # builds baselines/baseline.onnx
python tools/local_run.py --policy baselines/baseline.onnx --seed 1
python tools/read_records.py out/history
python tools/write_calibration.py                   # CALIBRATION.md (tiered live mix)
python tools/compound_solver.py --seed 0           # privileged compound solver (v0.6)
python tools/calib_v06.py --profile v06 --seeds 1 --per 2 --policies reference zero  # v0.6 calibration
NIST_PROFILE=v07 python tools/calib_v06.py --profile v07 --seeds 7 --per 8 \
  --policies reference v06_style compound_scripted zero --ref reference   # v0.7 calibration
python tools/train_ppo.py --steps 100000 --workers 2  # residual PPO learnability
```

Local runs use the public dev build. Live rounds also mix private build entropy into the
episode draw, so a local `--seed` has the same distribution as a live round but does not
reproduce it.

Every live round mixes ~25% easy / 35% medium / 40% hard (`difficulty_tier`).
The reference baseline is a soft-nearest-first insert/release servo on the biased obs.
`ObsOnlyScripted` is the strongest hand-coded obs-only controller (anti-scripting
gate: EMA + F/T spiral + jam retry). `tools/train_ppo.py` is the residual-PPO
learnability harness (scripted base + privileged demos; curve in `CALIBRATION.md`).
The privileged solver in `tools/reference_solver.py` is **not** shipped in the player.
See `CALIBRATION.md` for measured scores and wall times.

### Exact Docker loop (the same contract the platform runs)

```bash
docker build -f player/Dockerfile  -t nist-assembly-player  .
docker build -f referee/Dockerfile -t nist-assembly-referee .
docker network create nist-net
docker run -d --name nist-player --network nist-net --cpus 2 --memory 2g \
  -v "$PWD/baselines/baseline.onnx:/app/policy.onnx:ro" nist-assembly-player
docker run --rm --network nist-net --cpus 2 --memory 2g \
  -e MATCH_ID=local -e SEED=1 -e NUM_PLAYERS=1 -e PLAYER_URLS=http://nist-player:8000 \
  -e CONFIG_JSON="$(cat fixtures/input.json)" -v "$PWD/out:/data" nist-assembly-referee
cat out/result.json; docker rm -f nist-player; docker network rm nist-net
```

## Layout

| Path | What |
|---|---|
| `spec.yaml`, `input.schema.json`, `fixtures/input.json` | Competition spec (`apex.competition.v1`) and round input |
| `player/` | Player image: loads `/app/policy.onnx` over gym_v1 |
| `referee/` | Referee image: `nist_sim/` MuJoCo sim + scoring |
| `baselines/`, `test_policies/` | Reference + junk ONNX policies (`tools/make_policies.py`) |
| `tools/` | `local_run.py`, `read_records.py`, `make_policies.py`, `calibrate.py` |
| `tests/` | Integration tests (`pytest -q tests/`) |
| `CALIBRATION.md` | Junk / baseline / privileged reference numbers across seeds |
| `docs/` | Apex competition description (`description.md`) and docs page text (`competition.md`) |
