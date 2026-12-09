# Learned clumping, debris and gas disks: design

Status: draft, not approved. Branch `learned-clumping-debris-and-gas-disk-test`.

## Intent
A test branch where the learned model produces: small bodies growing into larger ones (planets), bodies sticking together,
impacts throwing debris, and gas disks around black holes. Planets form around stars only; no planets around black holes for now.

## Goals / non-goals
- Goals: one learned 2D model covering the behaviours above, scored against a classical reference simulation.
- Non-goals: planets near black holes, 3D, full relativity, magnetic fields, radiation, heating, 1e9-body scale.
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
- Gas and solids are never mixed in one scene for now.
- A planet is a clump of many equal-mass solid particles. Nothing merges or splits.

## Scenes
- impact: two aggregates colliding, speeds from sticking to shattering, no central body.
- star-disk: star plus solid particle disk.
- black-hole-gas: black hole plus gas disk.

## Learned model
- Start from `scripts/scatter_field.py` ScatterField with `massfeat`; add a particle-type input.
- Short range: a learned neighbour pair term taking gap, relative velocity and types (compare `scripts/scatter_contact.py`).
  Cost stays linear in particle count.
- Central star/black hole pull is learned from source mass. No hand-coded force in the model.
- Known risk: mass-ratio support has never passed here (fine-tunes failed the in-distribution gate; stage-1 mass channels
  ended inconclusive, undertrained).

## Stages (each trained and scored on its own against a frozen baseline)
1. Reference simulation and videos.
2. Contact: impact scenes.
3. Heavy central mass: star-disk.
4. Gas: black-hole-gas.
5. One model on all three.

## Proposed pass / kill lines (held-out seeds)
- Reference: without a central body, momentum drift under 1e-4 of total absolute momentum. Slow impact keeps at least 90%
  of mass in one clump; fastest impact leaves under 50% in the largest.
- Contact: error in largest-fragment mass fraction vs reference. Pass <= 0.10, kill > 0.25.
- Star-disk and black-hole-gas: L1 error of the radial mass profile (fraction of total mass) at the final tick.
  Pass <= 0.10, kill > 0.30. Star-disk also: largest-clump mass within 25% of reference (kill > 60%).
- Every learned arm must also beat the same model with the new pair term switched off.

## Constraints
Seed 4738. 50 epochs. Training on Polaris, one GPU by default, never more than two. Runs over 1 h checkpoint full state,
resume and trap SIGTERM. Fresh-reviewer check and diagnostic video on every result. Log every experiment.

## Left to the builder
Particle counts (start near 1e4 for videos, smaller for training), force constants, timestep, dataset size, rendering.
