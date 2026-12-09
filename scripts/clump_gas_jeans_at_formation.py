"""CPU: Jeans length and mass of the star_disk gas blob against its smoothing length at formation (sound speed and G from the run).
Usage: PYTHONPATH=. python scripts/clump_gas_jeans_at_formation.py CKPT_PT"""
import math
import sys
import time

import numpy as np
import torch

from scripts import clump_ref as R


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def main(path):
    p = R.Params()
    c = torch.load(path, map_location="cpu", weights_only=False)
    f = {k: torch.stack(v).numpy() for k, v in c["frames"].items()}
    typ = c["state"]["typ"].numpy()
    gas, sol = typ == 1, typ == 0
    P, ng, tick = f["P"], f["n_gas"], f["tick"]
    m = 100.0 / 10000
    log("START disk-average Jeans quantities (G=1, sound 1.0, 2D sheet with inverse-square gravity: lambda_J = c^2/(G Sigma))")
    area = math.pi * (120 ** 2 - 60 ** 2)
    sigma = gas.sum() * m / area
    omega = math.sqrt(1000 / 90 ** 3)
    log(f"gas Sigma {sigma:.2e}, lambda_J {p.sound**2 / sigma:.0f}, M_J {p.sound**4 / sigma:.0f} (disk gas mass {gas.sum() * m:.0f}); Toomre Q at r=90 gas only {p.sound * omega / (math.pi * sigma):.1f}")
    gi = np.nonzero(gas)[0]
    final = gi[ng[-1][gi] > 100]
    core = gi[np.linalg.norm(P[-1][gi] - np.median(P[-1][final], 0), axis=1) < 0.2]
    log("START blob: gas and solid mass within R of the core centre, gravity vs pressure acceleration at R (eps 0.5 softened; pressure ~ c^2/R at resolved scales, capped at ~c^2/h)")
    for t in [150, 180, 216, 240, 252, 264, 270, 276, 282, 288, 294, 300, 303, 306, 312]:
        centre = np.median(P[t][core], 0)
        out = [f"tick {int(tick[t])}"]
        for R_ in (1.5, 5.0):
            mg = (np.linalg.norm(P[t][gi] - centre, axis=1) < R_).sum() * m
            ms = (np.linalg.norm(P[t][sol] - centre, axis=1) < R_).sum() * m
            sig = mg / (math.pi * R_ ** 2)
            ag = (mg + ms) * R_ / (R_ ** 2 + p.eps ** 2) ** 1.5
            ap = p.sound ** 2 / max(R_, p.h)
            out.append(f"R={R_}: gas mass {mg:.2f} solid mass {ms:.2f} Sigma {sig:.3f} lambda_J {p.sound**2 / sig:.2f} M_J(sheet) {p.sound**4 / sig:.2f} gravity/pressure {ag / ap:.1f}")
        log(" | ".join(out))
    log(f"static scales: gas mass whose gravity equals pressure at R=h is c^2 h/G = {p.sound**2 * p.h:.2f}; one gas particle mass {m}")
    log("DONE")


if __name__ == "__main__":
    main(sys.argv[1])
