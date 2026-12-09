"""CPU smoke: star_disk gas core cutout (frame tick 8910) rerun with a barotropic equation of state in the gas pressure.
Usage: PYTHONPATH=. python scripts/clump_gas_barotropic_smoke.py CKPT_PT OUT_JSON"""
import dataclasses
import json
import math
import os
import sys
import time

import torch

from scripts import clump_ref as R

torch.set_num_threads(2)
FRAME_TICK = 8910
RADIUS = 8.0
RHO_CRIT = R.Params().sound ** 2 / (math.pi * R.Params().h)
RUNS = {"baseline": (False, 90), "barotropic": (True, 150)}


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def cutout(ckpt):
    f = {k: torch.stack(v) for k, v in ckpt["frames"].items()}
    t = int((f["tick"] == FRAME_TICK).nonzero()[0])
    typ = ckpt["state"]["typ"]
    gas = typ == R.GAS
    final = gas & (f["n_gas"][-1] > 100)
    core = (gas & ((f["P"][-1] - f["P"][-1][final].median(0).values).norm(dim=-1) < 0.2)).nonzero(as_tuple=True)[0]
    centre = f["P"][t][core].median(0).values.double()
    keep = ((f["P"][t].double() - centre).norm(dim=-1) < RADIUS) | (typ == R.STAR)
    return {"pos": f["P"][t].double()[keep], "vel": f["V"][t].double()[keep], "mass": f["M"][t].double()[keep],
            "typ": typ[keep], "alive": torch.ones(int(keep.sum()), dtype=torch.bool)}


def stats(s, p):
    light = s["alive"] & (s["typ"] < R.STAR)
    i, j = R.neighbour_pairs(s["pos"], p.h, light)
    n = torch.bincount(i, minlength=len(s["typ"]))
    gas = s["typ"] == R.GAS
    gi = (s["typ"][i] == R.GAS) & (s["typ"][j] == R.GAS)
    rho = R.gas_density(s["pos"], s["mass"], i[gi], j[gi], p)
    dense = gas & (n > 100)
    centre = s["pos"][dense if dense.any() else gas].median(0).values
    r = (s["pos"] - centre).norm(dim=-1)
    profile = {}
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8)]:
        sel = gas & (r >= lo) & (r < hi)
        profile[f"{lo}-{hi}"] = {"gas": int(sel.sum()), "median_density": float(rho[sel].median()) if sel.any() else None}
    core = gas & (r < 0.5)
    return {"max_gas_neighbours": int(n[gas].max()), "gas_over_100": int((n[gas] > 100).sum()), "profile": profile,
            "max_gas_density": float(rho[gas].max()),
            "core_median_density": float(rho[core].median()) if core.any() else None,
            "gas_above_rho_crit": int((rho[gas] > RHO_CRIT).sum()),
            "momentum": (s["mass"][:, None] * s["vel"]).sum(0).tolist(),
            "kinetic": float(0.5 * (s["mass"] * (s["vel"] ** 2).sum(-1)).sum())}


def potential(s, p):
    m, pos = s["mass"], s["pos"]
    light = s["typ"] < R.STAR
    d = torch.cdist(pos[light], pos[light])
    inv = ((d ** 2 + p.eps ** 2) ** -0.5) * m[light][:, None] * m[light][None, :]
    inv.fill_diagonal_(0)
    star = s["typ"] == R.STAR
    central = ((pos[light][:, None, :] - pos[star][None, :, :]).pow(2).sum(-1) + p.eps ** 2) ** -0.5 * m[light][:, None] * m[star][None, :]
    return float(-0.5 * inv.sum() - central.sum())


def run(name, state, base, flag, ticks):
    p = dataclasses.replace(base, barotropic=flag, rho_crit=RHO_CRIT)
    log(f"START {name}")
    s = {k: v.clone() for k, v in state.items()}
    rows = []
    p0 = None
    for tick in range(ticks + 1):
        if tick % 30 == 0:
            row = stats(s, p)
            row["tick"] = tick
            row["energy_kinetic_plus_gravity"] = row["kinetic"] + potential(s, p)
            rows.append(row)
            log(f"{name} tick {tick} max gas neighbours {row['max_gas_neighbours']} gas with >100 {row['gas_over_100']} max gas density {row['max_gas_density']:.3f} above rho_crit {row['gas_above_rho_crit']}")
        if tick < ticks:
            s = R.step(s, p)
            if not all(torch.isfinite(s[k]).all() for k in ("pos", "vel")):
                log(f"FAIL {name} non-finite at tick {tick}")
                rows.append({"tick": tick + 1, "non_finite": True})
                return rows
            mom = (s["mass"][:, None] * s["vel"]).sum(0)
            p0 = mom if p0 is None else p0
            rows[-1]["max_momentum_change_since_start"] = max(rows[-1].get("max_momentum_change_since_start", 0.0), float((mom - p0).norm()))
    log(f"DONE {name}")
    return rows


def main(path, out):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    base = R.Params()
    state = cutout(ckpt)
    log(f"cutout frame tick {FRAME_TICK}: {len(state['typ'])} particles, gas {int((state['typ'] == R.GAS).sum())}, rho_crit {RHO_CRIT:.4f}")
    result = {"seed": 4738, "frame_tick": FRAME_TICK, "n_particles": len(state["typ"]), "rho_crit": RHO_CRIT, "runs": {}}
    for name, (flag, ticks) in RUNS.items():
        result["runs"][name] = run(name, state, base, flag, ticks)
        with open(out, "w") as f:
            json.dump(result, f)
    for name, rows in result["runs"].items():
        log(f"{name}: " + " ".join(f"{r['tick']}:{r.get('max_gas_neighbours')}/{r.get('gas_over_100')}" for r in rows))
    if any(r.get("non_finite") for rows in result["runs"].values() for r in rows) or not os.path.getsize(out):
        log("FAIL non-finite values or empty output")
        sys.exit(1)
    log("FINISHED")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
