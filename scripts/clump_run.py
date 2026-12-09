"""Run one clumping reference scene: periodic checkpoints, saved trajectory, result.json and video.
Usage: python scripts/clump_run.py --scene impact --n 10000 --ticks 1000 --seed 4738 --speed-ratio 2 --substeps 20 --save-every 5 --out DIR --resume
Exit codes: 0 done or already done, 1 failure, 3 DIR holds a run with different arguments or code, 143 stopped by SIGTERM after checkpointing."""
import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from scripts import clump_ref, clump_scenes, scatter_scaling_ops
from scripts.clump_metrics import largest_clump_fraction, largest_clump_mass, radial_profile
from scripts.clump_ref import GAS, SOLID, STAR, Params, accelerations, neighbour_pairs, step

FORCES = ("gravity", "central", "contact", "gas", "drag")
PROFILE_EDGES = np.linspace(0, 192, 25).tolist()


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def build_scene(a):
    if a.scene == "impact":
        return clump_scenes.impact(a.n, a.speed_ratio, a.seed)
    return getattr(clump_scenes, a.scene)(a.n, a.seed)


def signature(a):
    code = b"".join(Path(m.__file__).read_bytes() for m in (clump_ref, clump_scenes, scatter_scaling_ops))
    return {"scene": a.scene, "n": a.n, "ticks": a.ticks, "seed": a.seed,
            "speed_ratio": a.speed_ratio if a.scene == "impact" else None, "save_every": a.save_every, "substeps": a.substeps,
            "params": asdict(Params(barotropic=a.barotropic, rho_crit=a.rho_crit, gas_solid_contact=a.gas_solid_contact)),
            "code": hashlib.sha256(code).hexdigest()[:16]}


def replace_with(path, write):
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    os.replace(tmp, path)


def local_density(state, p):
    light = state["alive"] & (state["typ"] < STAR)
    contact_range = 2 * p.radius + p.cohesion_width
    i, j = neighbour_pairs(state["pos"], max(p.h, contact_range), light)
    r = (state["pos"][i] - state["pos"][j]).norm(dim=-1)
    n = len(light)
    count = lambda keep: torch.bincount(i[keep], minlength=n)
    near = r < p.h
    norm = 10 / (math.pi * p.h ** 2)
    rho = (state["mass"] * norm).index_add(0, i[near], state["mass"][j[near]] * norm * (1 - r[near] / p.h) ** 3)
    return {"density": rho * light, "n_h": count(near), "n_contact": count(r < contact_range),
            "n_gas": count(near & (state["typ"][i] == GAS) & (state["typ"][j] == GAS))}


def record(frames, state, tick, p):
    acc = accelerations(state["pos"], state["vel"], state["mass"], state["typ"], state["alive"], p)
    extra = local_density(state, p)
    row = {"P": state["pos"], "V": state["vel"], "M": state["mass"], "density": extra["density"],
           **{"A_" + name: acc[name] for name in FORCES}}
    row = {key: value.float() for key, value in row.items()}
    row.update({key: extra[key].short() for key in ("n_h", "n_contact", "n_gas")})
    row.update({"alive": state["alive"], "tick": torch.tensor(tick)})
    for key, value in row.items():
        frames.setdefault(key, []).append(value.detach().cpu().clone())


def momentum(state):
    return (state["mass"][:, None] * state["vel"]).sum(0)


def clumping(state, p):
    light = state["alive"] & (state["typ"] < STAR)
    rho = local_density(state, p)["density"][light].cpu().numpy()
    return {"mass": largest_clump_mass(state, p), "fraction": largest_clump_fraction(state, p),
            "contrast": float(np.percentile(rho, 99) / np.median(rho)) if len(rho) else None,
            "alive_light": int(light.sum()),
            "profile": radial_profile(state, PROFILE_EDGES).tolist() if len(rho) else None}


def density_binned_forces(traj):
    typ = np.broadcast_to(traj["typ"], traj["alive"].shape)
    light = traj["alive"] & (typ < STAR)
    if not light.any():
        return None, {name: [None] * 8 for name in FORCES}
    edges = np.quantile(traj["density"][light], np.linspace(0, 1, 9))
    bins = np.searchsorted(edges[1:-1], traj["density"], side="right")
    applies = {"contact": light & (typ == SOLID), "gas": light & (typ == GAS)}
    medians = {}
    for name in FORCES:
        mask = applies.get(name, light)
        size = np.linalg.norm(traj["A_" + name][mask], axis=-1)
        which = bins[mask]
        medians[name] = [float(np.median(size[which == k])) if (which == k).any() else None for k in range(8)]
    return edges.tolist(), medians


def neighbour_stats(traj):
    typ = np.broadcast_to(traj["typ"], traj["alive"].shape)
    light = traj["alive"] & (typ < STAR)
    out = {}
    for name, key in (("within_h", "n_h"), ("within_contact", "n_contact")):
        frames = [row[keep] for row, keep in zip(traj[key], light) if keep.any()]
        out[name] = {"p99": float(np.percentile(np.concatenate(frames), 99)),
                     "p99_worst_frame": float(max(np.percentile(f, 99) for f in frames)),
                     "max": int(max(f.max() for f in frames))} if frames else None
    gas = light & (typ == GAS)
    out["mean_gas_gas_within_h"] = float(traj["n_gas"][gas].mean()) if gas.any() else None
    return out


def summarise(a, traj, start, end, drift):
    edges, medians = density_binned_forces(traj)
    pair = lambda key: {"start": start[key], "end": end[key]}
    return {"args": signature(a), "momentum_drift": drift,
            "largest_clump_mass": pair("mass"), "largest_clump_fraction": pair("fraction"),
            "density_contrast": pair("contrast"), "alive_light": pair("alive_light"),
            "radial_profile": None if a.scene == "impact" else {"edges": PROFILE_EDGES, **pair("profile")},
            "density_bin_edges": edges, "force_median_by_density": medians,
            "neighbours": neighbour_stats(traj)}


def render_video(out, scene, size=1080, fps=20):
    if not shutil.which("ffmpeg"):
        log(f"VIDEO SKIPPED no ffmpeg; rerun with the same arguments where it exists to render {out}/video.mp4")
        return
    traj = np.load(out / "traj.npz")
    pos, alive, typ = traj["P"], traj["alive"], traj["typ"]
    half = (2.0 if scene == "impact" else 1.25) * np.abs(pos[0]).max()
    colours = {SOLID: (255, 140, 60), GAS: (230, 230, 230), STAR: (255, 230, 90), STAR + 1: (80, 160, 255)}
    overlap = (230, 60, 200)

    def write(path):
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size}x{size}",
             "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        for t in range(len(pos)):
            image = np.zeros((size, size, 3), np.uint8)
            covered = {SOLID: np.zeros((size, size), bool), GAS: np.zeros((size, size), bool)}
            for kind, colour in colours.items():
                xy = pos[t][alive[t] & (typ == kind)]
                px = ((xy * [1, -1] / half + 1) * size / 2).astype(int)
                reach = 4 if kind >= STAR else 1
                px = px[((px >= reach) & (px < size - reach)).all(1)]
                for dx in range(-reach, reach + 1):
                    for dy in range(-reach, reach + 1):
                        image[px[:, 1] + dy, px[:, 0] + dx] = colour
                        if kind in covered:
                            covered[kind][px[:, 1] + dy, px[:, 0] + dx] = True
            image[covered[SOLID] & covered[GAS]] = overlap
            ffmpeg.stdin.write(image.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("ffmpeg failed")

    replace_with(out / "video.mp4", write)


def simulate(a, out, stop):
    p = Params(barotropic=a.barotropic, rho_crit=a.rho_crit, gas_solid_contact=a.gas_solid_contact)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sig = signature(a)
    ckpt_path = out / "ckpt.pt"
    if a.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["args"] != sig:
            log(f"FAIL {ckpt_path} belongs to a run with different arguments or code: {ckpt['args']}")
            return 3
        state = {key: value.to(device) for key, value in ckpt["state"].items()}
        tick, frames, drift, start = ckpt["tick"], ckpt["frames"], ckpt["drift"], ckpt["start"]
        p0, scale = ckpt["p0"].to(device), ckpt["scale"]
        log(f"START resume {out} at tick {tick}/{a.ticks} on {device}")
    else:
        log(f"START {out} ticks {a.ticks} on {device}")
        state = {key: value.to(device) for key, value in build_scene(a).items()}
        tick, frames, drift = 0, {}, 0.0
        start = clumping(state, p)
        p0 = momentum(state)
        scale = max((state["mass"] * state["vel"].norm(dim=-1)).sum().item(), 1e-300)
        record(frames, state, 0, p)

    def save():
        content = {"args": sig, "tick": tick, "state": {key: value.cpu() for key, value in state.items()},
                   "frames": frames, "drift": drift, "start": start, "p0": p0.cpu(), "scale": scale}
        replace_with(ckpt_path, lambda path: torch.save(content, path))

    began, first = time.time(), tick
    while tick < a.ticks:
        state = step(state, p, substeps=a.substeps)
        tick += 1
        if not all(torch.isfinite(state[key]).all() for key in ("pos", "vel", "mass")):
            log(f"FAIL non-finite state at tick {tick}")
            return 1
        drift = max(drift, (momentum(state) - p0).norm().item() / scale)
        if tick % a.save_every == 0 or tick == a.ticks:
            record(frames, state, tick, p)
        if stop or tick % a.ckpt_every == 0 or tick == a.ticks:
            save()
            rate = (time.time() - began) / (tick - first)
            log(f"checkpoint tick {tick}/{a.ticks} {rate:.3f} s/tick drift {drift:.2e}")
            if stop and tick < a.ticks:
                log("stopped by SIGTERM")
                return 143

    traj = {key: torch.stack(values).numpy() for key, values in frames.items()}
    traj["typ"] = state["typ"].cpu().numpy()
    replace_with(out / "traj.npz", lambda path: np.savez(path, **traj))
    result = summarise(a, traj, start, clumping(state, p), drift)
    replace_with(out / "result.json", lambda path: path.write_text(json.dumps(result, indent=1, allow_nan=False)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=["impact", "star_disk", "black_hole_gas"])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--seed", type=int, default=4738)
    parser.add_argument("--speed-ratio", type=float, default=1.0)
    parser.add_argument("--substeps", type=int, default=20)
    parser.add_argument("--barotropic", action="store_true")
    parser.add_argument("--rho-crit", type=float, default=0.2122)
    parser.add_argument("--gas-solid-contact", action="store_true")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--ckpt-every", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    stop = []
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    try:
        result = a.out / "result.json"
        if result.exists():
            found = json.loads(result.read_text()).get("args")
            if found != signature(a):
                log(f"FAIL {result} belongs to a run with different arguments or code: {found}")
                return 3
            log(f"already finished {a.out}")
        else:
            code = simulate(a, a.out, stop)
            if code:
                return code
        if not (a.out / "video.mp4").exists():
            render_video(a.out, a.scene)
        log(f"DONE {a.out}")
        return 0
    except Exception:
        traceback.print_exc()
        log(f"FAIL {a.out}")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
