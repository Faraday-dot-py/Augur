"""CPU smoke reruns of the star_disk gas collapse: cut a region around the forming core out of a saved frame and rerun it
isolated (plus the star) with one change at a time. Usage: PYTHONPATH=. python scripts/clump_gas_collapse_smoke_reruns.py CKPT_PT FRAME_TICK RUN_TICKS CUTOUT_RADIUS VARIANT [VARIANT ...]"""
import dataclasses
import sys
import time

import numpy as np
import torch

from scripts import clump_ref as R

torch.set_num_threads(2)

VARIANTS = {
    "baseline": ({}, 20, True),
    "gas-gravity-off": ({}, 20, False),
    "substeps-80": ({}, 80, True),
    "sound-3": ({"sound": 3.0}, 20, True),
    "viscosity-0": ({"viscosity": 0.0}, 20, True),
    "eps-at-h": ({"eps": 1.5}, 20, True),
}


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def cutout(ckpt, tick, radius):
    f = {k: torch.stack(v) for k, v in ckpt["frames"].items()}
    t = int((f["tick"] == tick).nonzero()[0])
    typ = ckpt["state"]["typ"]
    gas = typ == R.GAS
    final = gas & (f["n_gas"][-1] > 100)
    core = (gas & ((f["P"][-1] - f["P"][-1][final].median(0).values).norm(dim=-1) < 0.2)).nonzero(as_tuple=True)[0]
    centre = f["P"][t][core].median(0).values.double()
    keep = ((f["P"][t].double() - centre).norm(dim=-1) < radius) | (typ == R.STAR)
    state = {"pos": f["P"][t].double()[keep], "vel": f["V"][t].double()[keep], "mass": f["M"][t].double()[keep],
             "typ": typ[keep], "alive": torch.ones(int(keep.sum()), dtype=torch.bool)}
    return state


def gas_stats(state, p):
    light = state["alive"] & (state["typ"] < R.STAR)
    i, j = R.neighbour_pairs(state["pos"], p.h, light)
    n = torch.bincount(i, minlength=len(state["typ"]))
    g = state["typ"] == R.GAS
    return int(n[g].max()), int((n[g] > 100).sum())


def run(name, state, base, ticks, overrides, substeps, gas_gravity):
    p = dataclasses.replace(base, **overrides)
    original = R.light_gravity
    if not gas_gravity:
        def light_gravity(pos, mass, light, params):
            return original(pos, mass, light & (state["typ"] != R.GAS), params)
        R.light_gravity = light_gravity
    log(f"START {name}")
    s = {k: v.clone() for k, v in state.items()}
    rows = []
    try:
        for tick in range(0, ticks + 1):
            if tick % 30 == 0:
                rows.append((tick,) + gas_stats(s, p))
                log(f"{name} tick {tick} max gas neighbours {rows[-1][1]} gas with >100 {rows[-1][2]}")
            if tick < ticks:
                s = R.step(s, p, substeps=substeps)
                if not torch.isfinite(s["pos"]).all():
                    log(f"FAIL {name} non-finite at tick {tick}")
                    return rows
    finally:
        R.light_gravity = original
    log(f"DONE {name}")
    return rows


def main(path, tick, ticks, radius, names):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    base = R.Params()
    state = cutout(ckpt, tick, radius)
    log(f"cutout from frame tick {tick}: {len(state['typ'])} particles, gas {int((state['typ'] == R.GAS).sum())}, solids {int((state['typ'] == R.SOLID).sum())}")
    t = time.time()
    R.accelerations(state["pos"], state["vel"], state["mass"], state["typ"], state["alive"], base)
    log(f"one accelerations call {time.time() - t:.3f} s; estimate per variant at 20 substeps {(time.time() - t) * 20 * ticks / 60:.1f} min")
    results = {}
    for name in names:
        overrides, substeps, gas_gravity = VARIANTS[name]
        results[name] = run(name, state, base, ticks, overrides, substeps, gas_gravity)
    log("SUMMARY max gas neighbours / gas with >100 neighbours by tick")
    for name, rows in results.items():
        log(f"{name}: " + " ".join(f"{t}:{a}/{b}" for t, a, b in rows[::5]))
    log("FINISHED")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5:])
