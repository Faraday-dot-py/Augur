# Clumping Reference Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A classical 2D GPU simulation of sticking, shattering, gas, a star and a black hole that serves as truth data for the learned model.

**Architecture:** Fixed particle count with an `alive` mask. Gravity is all-pairs (existing `exact_acc`); contact, gas and drag use one sorted cell list. Stage 1 of the spec only; stages 2-6 get their own plans after this one scores.

**Tech Stack:** Python, torch (fp64), pytest, numpy, matplotlib/ffmpeg for video.

**Spec:** `docs/superpowers/specs/2026-12-08-learned-clumping-debris-and-gas-disk-design.md`

## Global Constraints
- Work in `/home/awebb/Research/Augur-clumping`. Tests: `/usr/bin/python3 -m pytest` (no local GPU; tests run on CPU with at most 600 particles).
- 2D, fixed particle count, kick-drift-kick, state is position, velocity, mass, type. No stored bonds.
- Types: 0 solid, 1 gas, 2 star, 3 black hole. G=1, gravity softening 0.5, output tick dt=0.1.
- Solid and gas particle mass is `100/n`, star and black hole mass 1000. Unit masses would give impact speeds the timestep cannot resolve.
- Seed 4738. Runs over 1 h checkpoint full state, resume, trap SIGTERM. Never more than 2 GPUs, one by default.
- The reference saves each force separately: `gravity`, `central`, `contact`, `gas`, `drag`.
- No comments unless the why is non-obvious. Descriptive names.

## Review Focus
- Two particles at identical positions: forces stay finite (Task 2).
- A scene with only one type, or no central body: no empty-selection crash (Task 2).
- Two particles captured by the black hole in the same step: both masses and momenta are added once (Task 3).
- Debris leaving to very large distance: cell keys stay unique and finite (Task 1).
- Resume from checkpoint reproduces the uninterrupted run (Task 6).

---

### Task 1: Neighbour pairs

**Files:** Create `scripts/clump_ref.py`; Test `tests/test_clump_ref.py`

**Interfaces:** Produces `neighbour_pairs(pos: Tensor[N,2], h: float, alive: BoolTensor[N]) -> (i: LongTensor, j: LongTensor)`: every ordered pair with `i != j`, both alive, distance `< h`.

- [ ] **Step 1: Write failing tests**

```python
def brute(pos, h, alive):
    d = torch.cdist(pos, pos)
    m = (d < h) & alive[:, None] & alive[None, :]
    m.fill_diagonal_(False)
    return set(map(tuple, m.nonzero().tolist()))

@pytest.mark.parametrize("outlier", [0.0, 1e7])
def test_neighbour_pairs_match_brute_force(outlier):
    torch.manual_seed(4738)
    pos = torch.rand(400, 2, dtype=torch.float64) * 20 - 10
    pos[0] += outlier
    alive = torch.ones(400, dtype=torch.bool); alive[5] = False
    i, j = neighbour_pairs(pos, 1.5, alive)
    assert set(zip(i.tolist(), j.tolist())) == brute(pos, 1.5, alive)
    assert len(i) == len(brute(pos, 1.5, alive))
```

- [ ] **Step 2:** Run `/usr/bin/python3 -m pytest tests/test_clump_ref.py -v`; expect FAIL (import error).
- [ ] **Step 3:** Implement: cells of side `h`, 64-bit key from the two cell indices, sort, `searchsorted` over the 9 neighbouring keys.
- [ ] **Step 4:** Re-run; expect PASS.
- [ ] **Step 5:** Commit `clumping reference: sorted cell-list neighbour pairs`.

### Task 2: Forces

**Files:** Modify `scripts/clump_ref.py`; Test `tests/test_clump_ref.py`

**Interfaces:**
- Consumes `neighbour_pairs`; `exact_acc(pos, eps, mass)` from `scripts/scatter_scaling_ops.py`.
- Produces `@dataclass Params(radius=0.25, k=2000.0, gamma=10.0, cohesion=20.0, cohesion_width=0.1, h=1.5, sound=1.0, viscosity=1.0, drag=1.0, eps=0.5, r_s=2.0, capture=6.0)`
- Produces `accelerations(pos, vel, mass, typ, alive, p: Params) -> dict[str, Tensor[N,2]]` with keys `gravity` (pairs of two light particles), `central` (any pair with a star or black hole, both sides), `contact`, `gas`, `drag`. The integrator uses their sum.

Force laws (`d = r - 2*radius`, `n` unit vector j to i, `u = d/cohesion_width`, `vn = (v_i - v_j)·n`):
- solid-solid, scalar along `n`: `d<0`: `-k*d`; `0<d<cohesion_width`: `-cohesion*4*u*(1-u)`; for any `d<cohesion_width` add `-gamma*vn`. This is an acceleration, not a force (solids all have equal mass), so stability does not depend on particle mass.
- gas-gas: `W(r) = 10/(pi h^2) * (1-r/h)^3`; `rho_i` includes self; `P = sound^2 * rho`; `a_i = -sum_j m_j (P_i/rho_i^2 + P_j/rho_j^2 + Q_ij) grad_i W`, `Q_ij = viscosity * max(0, -(v_ij·r_ij)) / (r^2 + 0.01 h^2) * 2/(rho_i+rho_j)`.
- gas-solid: force on i `= -drag * (1-r/h)^3 * (v_ij·rhat) * rhat`, equal and opposite on j.
- gravity: all alive pairs, softened. Any pair involving a black hole replaces softened Newtonian with magnitude `m_bh / max(r - r_s, r_s)^2` on the other particle, with equal and opposite force on the black hole.

- [ ] **Step 1: Write failing tests** (helper `scene(pos, vel, typ, mass)` builds the tensors)
  - `test_momentum_conserved`: 300 random particles, types mixed 0,1,2,3: for every key, `(mass[:,None]*a).sum(0).abs().max() <= 1e-8 * (mass[:,None]*a).abs().sum()`.
  - `test_coincident_particles_finite`: two solids and two gas at one point: `torch.isfinite(a).all()` for every key.
  - `test_cohesion_attracts_then_breaks`: `Params(eps=0.5)` with gravity subtracted: two resting solids at `r = 0.55` attract; at `r = 0.65` contact acceleration is `0` (abs < 1e-9).
  - `test_central_separated`: scene with no star or black hole has `central` exactly zero; star plus one particle has `gravity` exactly zero.
  - `test_overlap_repels`: at `r = 0.4` they separate.
  - `test_gas_pushes_apart` and `test_single_type_scene` (all gas, then all solid): finite, and two gas particles at `r = 0.5` have outward contact-free acceleration.
- [ ] **Step 2:** Run; expect FAIL. **Step 3:** Implement. **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `clumping reference: gravity, contact, gas and drag forces`.

### Task 3: Integrator and black hole capture

**Files:** Modify `scripts/clump_ref.py`; Test `tests/test_clump_ref.py`

**Interfaces:**
- Produces `step(state: dict, p: Params, dt: float = 0.1, substeps: int = 20) -> dict`; keys `pos, vel, mass, typ, alive`.
- A particle within `p.capture` of a black hole gets `alive=False`, `mass=0`; the black hole takes its mass and momentum, position moves to the joint centre of mass.

- [ ] **Step 1: Write failing tests**
  - `test_two_captures_same_step`: black hole mass 100 at origin, two unit particles inside capture: after one step `mass[bh] == 102`, total momentum unchanged to 1e-9, both dead.
  - `test_momentum_drift_without_central_body`: 200 solids, 100 ticks: `|P(T)-P(0)| < 1e-4 * (m*|v|).sum()`.
  - `test_kepler_orbit_closes`: star 1000, one particle of mass 0.01 circular at r=80, one period: radius within 1%.
- [ ] **Step 2:** FAIL. **Step 3:** Implement kick-drift-kick, capture checked each substep. **Step 4:** PASS.
- [ ] **Step 5:** Commit `clumping reference: integrator and black hole capture`.

### Task 4: Scenes

**Files:** Create `scripts/clump_scenes.py`; Test `tests/test_clump_scenes.py`

**Interfaces:** Produces `impact(n, speed_ratio, seed)`, `star_disk(n, seed, gas_frac=0.5, star_mass=1000.0, r_in=60, r_out=120, seed_clumps=5, clump_size=n//100)`, `black_hole_gas(n, seed, bh_mass=1000.0, r_in=30, r_out=100)`; each returns the `step` state dict. `speed_ratio` is relative speed over mutual escape speed. Disks start on circular orbits; the central body is index 0; momentum is zeroed. `gas_frac=0` gives the stage-3 solid-only disk.

- [ ] **Step 1: Write failing tests:** same seed gives identical tensors; particle count is `n` plus the central body; total momentum `< 1e-8`; no two solids overlap by more than `0.5*radius` at start; `star_disk(gas_frac=0)` has no type 1.
- [ ] **Step 2:** FAIL. **Step 3:** Implement (hex-packed aggregates). **Step 4:** PASS.
- [ ] **Step 5:** Commit `clumping reference: impact, star-disk and black-hole scenes`.

### Task 5: Metrics

**Files:** Create `scripts/clump_metrics.py`; Test `tests/test_clump_metrics.py`

**Interfaces:** Produces
- `largest_clump_mass(state, p) -> float`: connected components of alive solids with `r < 2*radius + cohesion_width`.
- `largest_clump_fraction(state, p) -> float`: that over total alive solid mass; `0.0` if no solids.
- `radial_profile(state, edges) -> Tensor`: mass fraction per radius bin around particle 0, central body excluded, plus one overflow bin; sums to 1.
- `profile_error(a, b) -> float`: `(a-b).abs().sum()`.

- [ ] **Step 1: Write failing tests:** a 3-chain plus a separate pair gives mass 3 and fraction 0.6; no solids gives 0.0; profile sums to 1 with a particle at r=1e7; `profile_error(a, a) == 0`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Commit `clumping reference: clump and radial profile metrics`.

### Task 6: Runner, video, calibration on Polaris

**Files:** Create `scripts/clump_run.py`, `scripts/polaris_clump_reference_calibration.sh`; Test `tests/test_clump_run.py`; Modify `docs/debugging/experiment-log.md`

**Interfaces:** CLI `--scene {impact,star_disk,black_hole_gas} --n --ticks --seed --speed-ratio --out DIR --resume`. Writes `DIR/traj.npz` (`P` (T,N,2), `V`, `M` (T,N), `typ`, `alive` (T,N), and per-force `A_gravity, A_central, A_contact, A_gas, A_drag` (T,N,2) at each saved tick), `DIR/result.json` (momentum drift, largest clump mass at start and end, median magnitude of each force in 8 local-density bins, 99th percentile neighbour count within `h` and within `2*radius+cohesion_width`), `DIR/ckpt.pt` (full state and tick), `DIR/video.mp4`. Fails nonzero on non-finite state or on a foreign `result.json` (different arguments).

- [ ] **Step 1: Write failing test** `test_resume_matches_uninterrupted`: 100 particles, 20 ticks straight vs stop at 10 then `--resume`: `P` equal to 1e-9. And `test_foreign_result_rejected`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement with timestamped START/DONE/FAIL lines and SIGTERM checkpoint. **Step 4:** PASS.
- [ ] **Step 5:** Commit `clumping reference: runner with checkpoint and video`.
- [ ] **Step 6:** Before submitting, write the pass lines in the experiment log: momentum drift < 1e-4 (impact); largest fraction >= 0.9 at speed ratio 0.5 and < 0.5 at ratio 6; star-disk largest clump at least doubles; 99th percentile neighbour count within contact range at most 16 (amended 2026-12-08; see experiment log).
- [ ] **Step 7:** Submit one 1-GPU job at n=1e4: impact at ratios 0.5, 1, 2, 4, 6 and both disks. Record start, predicted end and limit; arm a wakeup.
- [ ] **Step 8:** Fresh reviewers: one recomputes the numbers, one describes the videos with `docs/debugging/frame-artifact-review-prompt.md`. Log the verdict. Constants may be retuned at most twice; then stop and report to Adam.
- [ ] **Step 9:** Commit results, key metrics in the message.
