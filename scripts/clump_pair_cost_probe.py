"""CPU probe: neighbour-pair counts and per-term cost of clump_ref.accelerations for a star_disk checkpoint vs the tick-0 scene.
Usage: PYTHONPATH=. python scripts/clump_pair_cost_probe.py CKPT_PT"""
import sys
import time

import torch

from scripts import clump_ref as R, clump_scenes as S


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def timed(f, n=3):
    f()
    t = time.time()
    for _ in range(n):
        f()
    return (time.time() - t) / n


def main(path):
    p = R.Params()
    contact_range = 2 * p.radius + p.cohesion_width
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    scenes = {"tick0": S.star_disk(10000, 4738), f"tick{ckpt['tick']}": ckpt["state"]}
    for name, s in scenes.items():
        log(f"START {name}")
        pos, vel, mass, typ, alive = (s[k] for k in ("pos", "vel", "mass", "typ", "alive"))
        light = alive & (typ < R.STAR)
        i, j = R.neighbour_pairs(pos, max(p.h, contact_range), light)
        r2 = ((pos[i] - pos[j]) ** 2).sum(-1)
        solid = (typ[i] == R.SOLID) & (typ[j] == R.SOLID) & (r2 < contact_range ** 2)
        gas = (typ[i] == R.GAS) & (typ[j] == R.GAS) & (r2 < p.h ** 2)
        mixed = (typ[i] != typ[j]) & (r2 < p.h ** 2)
        log(f"pairs candidate {len(i)} solid-contact {int(solid.sum())} gas-gas {int(gas.sum())} mixed {int(mixed.sum())}")
        count = torch.bincount(i, minlength=len(typ))
        for kind, label in ((R.SOLID, "solid"), (R.GAS, "gas")):
            m = light & (typ == kind)
            log(f"{label} neighbours within h: mean {count[m].float().mean():.1f} max {int(count[m].max())}")
        log("seconds neighbour_pairs %.3f gravity %.3f contact %.3f gas %.3f drag %.3f full %.3f" % (
            timed(lambda: R.neighbour_pairs(pos, max(p.h, contact_range), light)),
            timed(lambda: R.light_gravity(pos, mass, light, p)),
            timed(lambda: R.contact_acc(pos, vel, i[solid], j[solid], p)),
            timed(lambda: R.gas_acc(pos, vel, mass, i[gas], j[gas], p)),
            timed(lambda: R.drag_acc(pos, vel, i[mixed], j[mixed], p)),
            timed(lambda: R.accelerations(pos, vel, mass, typ, alive, p), 2)))
        log(f"DONE {name}")
    log("FINISHED")


if __name__ == "__main__":
    main(sys.argv[1])
