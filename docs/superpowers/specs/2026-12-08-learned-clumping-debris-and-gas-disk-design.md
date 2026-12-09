# Learned clumping, debris and gas disks: design

Status: draft, not approved. Branch `learned-clumping-debris-and-gas-disk-test`.

## Intent
A test branch where the learned model produces: small bodies growing into larger ones (planets), bodies sticking together,
impacts throwing debris, and gas disks around black holes. Planets form around stars only; no planets around black holes for now.

Accuracy against the reference matters most, ahead of video quality and particle count (Adam, 2026-12-08).

## Goals / non-goals
- Goals: one learned 2D model covering the behaviours above, scored against a classical reference simulation.
- 2D first. If 2D passes its pass lines, extend to 3D (Adam, 2026-12-08).
- Non-goals: planets near black holes, full relativity, magnetic fields, radiation, heating, 1e9-body scale.
- Failure even if it runs: clumps that appear only because of model error, or debris scripted by a rule.

## Approaches
1. Classical simulation only: all behaviours quickly, nothing learned.
2. Merge/split rules: large scenes, debris is scripted, particle count changes.
3. Train the learned model on all of it (chosen by Adam, 2026-12-08). Needs approach 1 as its data source.

## Reference simulation (builder's first part; proposal)
2D, GPU, cell-list neighbours, fixed particle count, kick-drift-kick.
- Self-gravity: softened, as in the current scatter-field data.
- Star: one heavy particle, softened Newtonian.
- Black hole: one heavy particle, Paczynski-Wiita pull -GM/(r-r_s)^2; particles inside a capture radius are masked out and
  their mass and momentum added to the black hole.
- Solid-solid: spring repulsion on overlap, normal damping, short-range cohesion. Cohesion depends only on the current gap
  (no stored bonds), so the state stays position, velocity, mass, type.
- Gas-gas: density-based pressure and viscosity over neighbours.
- Star disks hold both gas and solids (Adam, 2026-12-08), coupled by a drag that depends on relative velocity and conserves
  momentum. Black hole disks are gas only.
- A planet is a clump of many equal-mass solid particles. Nothing merges or splits.

## Scenes
- impact: two aggregates colliding, speeds from sticking to shattering, no central body.
- star-disk: star plus a disk of gas and solid particles, seeded with a few small clumps among loose particles.
- black-hole-gas: black hole plus gas disk.

## Learned models (revised with Adam, 2026-12-08)
One model per force; accelerations are summed on each particle. Gravity is never switched off by density. Local models act
only where a partner of the right type is in reach, so they gate themselves; no average-mass switch.

| Model | Runs on | Algorithm: reuse or new | Fallback if it misses its pass line |
|---|---|---|---|
| Gravity | every particle | reuse `ScatterField` (`scripts/scatter_field.py`), wider grid, retrained for light masses | Barnes-Hut (`scripts/barnes_hut_2d.py`) |
| Star / black hole pull | every particle | new: small network of distance, times central mass, radial; equal and opposite on the centre | exact formula |
| Contact | solids with a solid in reach | partly reuse the pair design in `scripts/scatter_contact.py`; trained from scratch | reference formula on neighbour pairs |
| Gas | gas with gas in reach | new: local density pass, then pair network | reference formula on neighbour pairs |
| Drag | gas-solid in reach | new: pair network | reference formula on neighbour pairs |
| Neighbour search | local forces | reuse the scatter field's cell list | none |

- Neighbour models see at most the 16 nearest, so cost is linear in particle count at any density. Gas reach is set so the
  reference stays within that (shorten the reach if not). Pairwise terms are acceptable to Adam; optimise where possible.
- The gravity grid must cover the scenes: the current one is 64 units wide and disks reach radius 120. Keep cell size 0.5 and
  widen (about 256 units, 512 cells); scenes are not shrunk.
- Barnes-Hut runs beside the learned gravity from the start. It was 2-8x more accurate than the scatter field at 1e4-1e5
  (job 11172, KILL). Any fallback used is reported as not learned.
- Models are trained and scored separately against their own reference force, then run together; joint fine-tune only if the
  combination fails.
- The central term replaces plain mass retraining of the grid, which did not pass (jobs 13166, 13236, 13869).

## Stages (each trained and scored on its own against a frozen baseline)
1. Reference simulation and videos.
2. Contact: impact scenes.
3. Heavy central mass: star with a solid-only disk.
4. Gas: black-hole-gas.
5. Gas-solid drag: full star-disk.
6. One model on all three scenes.
7. 3D, only if 2D passes. Gets its own design.

## Proposed pass / kill lines (held-out seeds)
- Reference: without a central body, momentum drift under 1e-4 of total absolute momentum. Slow impact keeps at least 90%
  of mass in one clump; fastest impact leaves under 50% in the largest.
- Contact: error in largest-fragment mass fraction vs reference. Pass <= 0.10, kill > 0.25.
- Star-disk and black-hole-gas: L1 error of the radial mass profile (fraction of total mass) at the final tick.
  Pass <= 0.10, kill > 0.30. Star-disk also: largest-clump mass within 25% of reference (kill > 60%).
- Star-disk growth (Adam, 2026-12-08): in the reference the largest clump must at least double in mass, or the scene is not
  valid for scoring; the model is then held to the largest-clump line above.
- A stage that does not pass gets up to two separate fix attempts, then work stops and Adam gets the results (2026-12-08).
- Every learned arm must also beat the same setup retrained without that stage's new model.

## Calls made by Claude after the builder check (correct any)
- The gas model takes each particle's local density, because gas pressure depends on all neighbours together.
- Central pull: anything short of the star-with-solid-disk pass line (stage 3) triggers the exact-force fallback.
- Stage 1 also measures each force's size against local density, to see where short-range gravity could be skipped.
- Pass lines are scored at about 1e4 particles, on held-out seeds, even if training scenes are smaller.
- The "local models off" comparison is retrained without the term, not just zeroed.

## Constraints
Seed 4738. 50 epochs. Training on Polaris, one GPU by default, never more than two. Runs over 1 h checkpoint full state,
resume and trap SIGTERM. Fresh-reviewer check and diagnostic video on every result. Log every experiment.

## Left to the builder
Particle counts (start near 1e4 for videos, smaller for training), force constants, timestep, dataset size, rendering.
