"""CPU analysis: when, where and how the star_disk gas core formed, from saved frames of a checkpoint.
Usage: PYTHONPATH=. python scripts/clump_gas_collapse_history.py CKPT_PT"""
import sys
import time

import numpy as np
import torch


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def main(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    f = {k: torch.stack(v).numpy() for k, v in c["frames"].items()}
    typ = c["state"]["typ"].numpy()
    gas = typ == 1
    tick = f["tick"]
    P, V, ng, rho = f["P"], f["V"], f["n_gas"], f["density"]
    star = P[:, 0]
    log("START per-frame gas statistics")
    for t in range(0, len(tick), 10):
        g = gas & f["alive"][t].astype(bool)
        r = np.linalg.norm(P[t][g] - star[t], axis=1)
        log(f"tick {int(tick[t])} t={tick[t]*0.1:.0f}: gas {g.sum()} n_gas mean {ng[t][g].mean():.1f} p99 {np.percentile(ng[t][g],99):.0f} max {ng[t][g].max()} "
            f"rho max {rho[t][g].max():.2f} median {np.median(rho[t][g]):.3f} gas with n_gas>100: {(ng[t][g]>100).sum()} r_star median {np.median(r):.1f}")
    final = gas & (ng[-1] > 100)
    ids = np.nonzero(final)[0]
    log(f"core members (n_gas>100 at tick {int(tick[-1])}): {len(ids)}")
    first = np.array([np.argmax(ng[:, i] > 100) if (ng[:, i] > 100).any() else -1 for i in ids])
    log(f"first frame with n_gas>100 per member: min {tick[first[first>=0]].min()} median {np.median(tick[first[first>=0]])} max {tick[first[first>=0]].max()}; never {(first<0).sum()}")
    hist, edges = np.histogram(tick[first[first >= 0]], bins=20)
    log("join-tick histogram " + " ".join(f"{int(e)}:{h}" for e, h in zip(edges, hist)))
    r0 = np.linalg.norm(P[0][ids] - P[0][0], axis=1)
    rall = np.linalg.norm(P[0][gas] - P[0][0], axis=1)
    log(f"initial radius members: min {r0.min():.1f} median {np.median(r0):.1f} max {r0.max():.1f}; all gas {rall.min():.1f}-{rall.max():.1f}")
    ang = np.arctan2(*(P[0][ids] - P[0][0]).T[::-1])
    log(f"initial azimuth of members: mean resultant length {abs(np.exp(1j*ang).mean()):.3f} (0 spread, 1 same angle)")
    centre = np.median(P[-1][ids], axis=0)
    cr = np.linalg.norm(centre - star[-1])
    log(f"final core centre {centre} radius from star {cr:.1f}")
    for t in range(0, len(tick), 20):
        pc = P[t][ids]
        m = np.median(pc, axis=0)
        sp = np.linalg.norm(V[t][ids] - np.median(V[t][ids], axis=0), axis=1)
        rs = np.linalg.norm(pc - m, axis=1)
        log(f"tick {int(tick[t])}: member median centre {m.round(1)} r_star {np.linalg.norm(m-star[t]):.1f} median/90pct radius about centre {np.median(rs):.2f}/{np.percentile(rs,90):.2f} velocity dispersion median {np.median(sp):.3f} 90pct {np.percentile(sp,90):.3f}")
    log("DONE")


if __name__ == "__main__":
    main(sys.argv[1])
