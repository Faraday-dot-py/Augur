"""Class-project evaluation harness: constant-velocity, soup B, conservative token
models and an optional GNS-style baseline, all started from the same true state
on held-out seed sets. Per scene: err@1..20 (and out to --steps), energy per ball vs
truth, total-momentum error, first non-finite step. Per model: y-wall restitution vs
speed 3-80. Optional 1,000-ball x 500-step stability run. Aggregates over scenes with
bootstrap 95% CIs (2000 draws, seed 4738). Per-scene results are cached under
<out-dir>/cache, so a rerun skips finished scenes (delete the cache to force a recompute).

Usage: PYTHONPATH=. python3 scripts/eval_class_harness.py [--gns-ckpt results/gns_style.pt] [--stability]
Training touched seed 4738 (scene sampler) and 9000 (validation scenes) in scripts/train_conservative.py;
12000 is untouched. Eval scenes use make_scenario_uniform(Random(seed + i)), a different generator.
"""
import argparse
import json
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import torch

from model.dataset import make_scenario_uniform
import scripts.energy_probe2 as p2
from scripts.ball_1k_rollout import truth
from scripts.energy_fix_common import build_model
from scripts.energy_probe import energy

DT, G = 0.15, 9.0
SEED_SETS = [4738, 9000, 12000]
SCENARIOS = {"balls-4-box-20": (4, 20), "balls-100-box-100": (100, 100)}
SPEEDS = [3, 6, 10, 15, 20, 30, 40, 60, 80]
ERR_TICKS = list(range(1, 21))
E_TICKS = (20, 50, 100)
BOOT_DRAWS, BOOT_SEED = 2000, 4738
STAB_TICKS = [1, 5, 10, 20, 50, 100, 200, 300, 400, 500]


class ConstantVelocity:
    def __init__(self, n):
        self.n = n
        self.dt = DT
        self.dynamics = SimpleNamespace(hidden_dim=1, cell_graph=False)

    def step_free(self, positions, velocities, hidden, render=False):
        hi = self.n - 1.0
        pos = positions + velocities * self.dt
        vel = velocities
        low, high = pos < 0.0, pos > hi
        pos = torch.where(low, -pos, torch.where(high, 2 * hi - pos, pos))
        vel = torch.where(low | high, -vel, vel)
        return pos, vel, hidden, None

    def to(self, device):
        return self


def load_gns(ckpt, n, device):
    from model.gns_baseline import load_gns_baseline
    return load_gns_baseline(ckpt, n, device)


def build(kind, ckpt, n, device):
    if kind == "constant-velocity":
        return ConstantVelocity(n)
    if kind == "gns":
        return load_gns(ckpt, n, device)
    return build_model(kind, ckpt, n, device)


def default_models(gns_ckpt):
    specs = {"constant-velocity": ("constant-velocity", None),
             "soup-b": ("soupb", "checkpoints/token_model_soup_b.pt"),
             "cons-pure": ("cons", "results/cons_pure.pt"),
             "cons-pure-100": ("cons", "results/cons_pure_100.pt")}
    if gns_ckpt:
        specs["gns-style"] = ("gns", gns_ckpt)
    return specs


def bad_state(pos, vel):
    return not (bool(torch.isfinite(pos).all() and torch.isfinite(vel).all()) and float(pos.abs().max()) < 1e4)


def run_scene(model, tp, tv, steps, device):
    nb = tp.shape[1]
    pos, vel = torch.from_numpy(tp[0]).to(device), torch.from_numpy(tv[0]).to(device)
    hid = torch.zeros(nb, model.dynamics.hidden_dim, device=device)
    err, e, mom, first_bad = [], [], [], None
    with torch.no_grad():
        for t in range(steps + 1):
            if first_bad is not None:
                err.append(math.nan)
                e.append(math.nan)
                mom.append(math.nan)
                continue
            tpt, tvt = torch.from_numpy(tp[t]).to(device), torch.from_numpy(tv[t]).to(device)
            err.append(float((pos - tpt).norm(dim=1).mean()))
            e.append(float(energy(pos, vel, G).mean()))
            mom.append(float((vel.sum(0) - tvt.sum(0)).norm()))
            if t < steps:
                pos, vel, hid, _ = model.step_free(pos, vel, hid, render=False)
                if bad_state(pos, vel):
                    first_bad = t + 1
    return {"err": err, "E_model": e, "mom_err": mom, "first_nonfinite": first_bad}


def truth_energy(tp, tv):
    return [float(energy(torch.from_numpy(tp[t]), torch.from_numpy(tv[t]), G).mean()) for t in range(tp.shape[0])]


def cache_path(out_dir, scenario, seed, i, name):
    return os.path.join(out_dir, "cache", scenario, f"{seed}_{i}_{name}.json")


def load_cached(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def to_json(o):
    return o.item() if hasattr(o, "item") else o.tolist()


def save_cached(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=to_json)
    os.replace(tmp, path)


def scene_loop(specs, device, seeds, scenes, steps, out_dir):
    models = {}
    out = {name: {sc: {str(s): [] for s in seeds} for sc in SCENARIOS} for name in specs}
    for sc, (nb, n) in SCENARIOS.items():
        for seed in seeds:
            for i in range(scenes):
                paths = {name: cache_path(out_dir, sc, seed, i, name) for name in specs}
                cached = {name: load_cached(p) for name, p in paths.items()}
                todo = [name for name, c in cached.items() if c is None]
                if todo:
                    balls = make_scenario_uniform(nb, n, 2.3, random.Random(seed + i))
                    tp, tv = truth(balls, n, steps, DT, G, 0.75, 400.0, 8, device)
                    et = truth_energy(tp, tv)
                    for name in todo:
                        if (name, n) not in models:
                            kind, ckpt = specs[name]
                            models[(name, n)] = build(kind, ckpt, n, device)
                        model = models[(name, n)]
                        model.dynamics.cell_graph = nb > 50
                        res = run_scene(model, tp, tv, steps, device)
                        res["E_truth"] = et
                        save_cached(paths[name], res)
                        cached[name] = res
                for name in specs:
                    out[name][sc][str(seed)].append(cached[name])
                print(sc, seed, i, "computed" if todo else "cached", flush=True)
    return out


def wall_restitution(specs, device, out_dir):
    out = {}
    p2.SPEEDS = SPEEDS
    for name, (kind, ckpt) in specs.items():
        path = os.path.join(out_dir, "cache", "wall", f"{name}.json")
        res = load_cached(path)
        if res is None:
            model = build(kind, ckpt, 800, device)
            model.dynamics.cell_graph = False
            res = p2.wall_curve(model, device)
            save_cached(path, res)
        out[name] = res
    return out


def stability(specs, device, out_dir, balls, steps, seed):
    n = max(100, math.ceil(10 * math.sqrt(balls)))
    out, tp, tv = {}, None, None
    for name, (kind, ckpt) in specs.items():
        path = os.path.join(out_dir, "cache", "stability", f"{name}_{balls}_{steps}_{seed}.json")
        res = load_cached(path)
        if res is None:
            if tp is None:
                scene = make_scenario_uniform(balls, n, 2.3, random.Random(seed))
                tp, tv = truth(scene, n, steps, DT, G, 0.75, 400.0, 8, device)
            model = build(kind, ckpt, n, device)
            model.dynamics.cell_graph = True
            r = run_scene(model, tp, tv, steps, device)
            rows = {}
            for t in STAB_TICKS:
                if t <= steps and not math.isnan(r["err"][t]):
                    rows[str(t)] = {"err": r["err"][t], "E_model": r["E_model"][t],
                                    "E_truth": float(energy(torch.from_numpy(tp[t]), torch.from_numpy(tv[t]), G).mean())}
            res = {"first_nonfinite": r["first_nonfinite"], "rows": rows}
            save_cached(path, res)
        out[name] = res
    return out


def bootstrap(values, draws=BOOT_DRAWS, seed=BOOT_SEED):
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(draws, len(v)))
    means = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)), "n": int(len(v))}


def scene_metrics(sc, steps):
    et100 = sc["E_truth"][steps]
    drift = (sc["E_model"][steps] - et100) / abs(et100)
    m = {f"err@{k}": sc["err"][k] for k in ERR_TICKS}
    m.update({f"E_model@{t}": sc["E_model"][t] for t in E_TICKS})
    m.update({f"E_truth@{t}": sc["E_truth"][t] for t in E_TICKS})
    m["energy_drift@100"] = drift
    m["abs_energy_drift@100"] = abs(drift)
    m["mom_err@100"] = sc["mom_err"][steps]
    m["finite"] = float(sc["first_nonfinite"] is None)
    return m


def aggregate(scenes_out, steps):
    agg = {}
    for name, per_sc in scenes_out.items():
        agg[name] = {}
        for sc, per_seed in per_sc.items():
            groups = {str(s): v for s, v in per_seed.items()}
            groups["all"] = [x for v in per_seed.values() for x in v]
            agg[name][sc] = {}
            for g, items in groups.items():
                rows = [scene_metrics(x, steps) for x in items]
                agg[name][sc][g] = {k: bootstrap([r[k] for r in rows]) for k in rows[0]}
    return agg


def fmt(b, d=3):
    return f"{b['mean']:.{d}f} [{b['lo']:.{d}f}, {b['hi']:.{d}f}]"


def markdown(agg, wall, stab, meta):
    L = [f"# Class evaluation harness results", "",
         f"Scenes per (scenario, seed set): {meta['scenes']}; seed sets {meta['seeds']}; ticks {meta['steps']}; "
         f"mean [bootstrap 95% CI over scenes, {BOOT_DRAWS} draws, seed {BOOT_SEED}]. Energy is kinetic minus g*x per ball. "
         f"Drift = (E_model - E_truth)/|E_truth| at tick 100.", ""]
    for sc in SCENARIOS:
        L += [f"## {sc}, all seed sets pooled", "",
              "| model | err@1 | err@5 | err@10 | err@20 | E@20 | E@50 | E@100 | E truth@100 | drift@100 | abs drift@100 | mom err@100 | finite |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in agg:
            a = agg[name][sc]["all"]
            L.append(f"| {name} | " + " | ".join(fmt(a[k]) for k in ("err@1", "err@5", "err@10", "err@20", "E_model@20", "E_model@50", "E_model@100",
                                                                     "E_truth@100", "energy_drift@100", "abs_energy_drift@100", "mom_err@100"))
                     + f" | {a['finite']['mean']:.2f} |")
        L.append("")
        L += [f"### {sc}, per seed set (err@10 and abs drift@100)", "", "| model | " + " | ".join(f"{s} err@10 | {s} abs drift" for s in meta["seeds"]) + " |",
              "|---|" + "---|---|" * len(meta["seeds"])]
        for name in agg:
            L.append(f"| {name} | " + " | ".join(f"{fmt(agg[name][sc][str(s)]['err@10'])} | {fmt(agg[name][sc][str(s)]['abs_energy_drift@100'])}"
                                                 for s in meta["seeds"]) + " |")
        L.append("")
    if wall:
        L += ["## y-wall restitution (vy_after / |vy_in|, truth 1.0)", "", "| model | " + " | ".join(str(s) for s in SPEEDS) + " |",
              "|---|" + "---|" * len(SPEEDS)]
        for name, rows in wall.items():
            ys = {r["speed_in"]: r["model_ratio"] for r in rows if r["wall"] == "y_wall"}
            L.append(f"| {name} | " + " | ".join(f"{ys[s]:.2f}" for s in SPEEDS) + " |")
        L.append("")
    if stab:
        L += ["## Stability, 1000 balls x 500 steps", "", "| model | first non-finite | err@10 | err@100 | err@500 | E@500 | E truth@500 |", "|---|---|---|---|---|---|---|"]
        for name, r in stab.items():
            rows = r["rows"]
            def g(t, k):
                return f"{rows[str(t)][k]:.3f}" if str(t) in rows else "n/a"
            L.append(f"| {name} | {r['first_nonfinite']} | {g(10, 'err')} | {g(100, 'err')} | {g(500, 'err')} | {g(500, 'E_model')} | {g(500, 'E_truth')} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gns-ckpt", default=None)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model names to run")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEED_SETS)
    ap.add_argument("--scenes", type=int, default=12, help="scenes per (scenario, seed set)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--stability", action="store_true")
    ap.add_argument("--stability-balls", type=int, default=1000)
    ap.add_argument("--stability-steps", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="results/class_harness")
    args = ap.parse_args()
    specs = default_models(args.gns_ckpt)
    if args.models:
        specs = {k: v for k, v in specs.items() if k in args.models}
    for name, (kind, ckpt) in specs.items():
        if ckpt and not os.path.exists(ckpt):
            raise FileNotFoundError(f"{name}: checkpoint {ckpt} missing")
    os.makedirs(args.out_dir, exist_ok=True)
    scenes_out = scene_loop(specs, args.device, args.seeds, args.scenes, args.steps, args.out_dir)
    agg = aggregate(scenes_out, args.steps)
    wall = wall_restitution(specs, args.device, args.out_dir)
    stab = stability(specs, args.device, args.out_dir, args.stability_balls, args.stability_steps, 4738) if args.stability else None
    meta = {"scenes": args.scenes, "seeds": args.seeds, "steps": args.steps, "models": {k: list(v) for k, v in specs.items()},
            "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED}, "scenarios": {k: list(v) for k, v in SCENARIOS.items()}}
    with open(os.path.join(args.out_dir, "class_harness_results.json"), "w") as f:
        json.dump({"meta": meta, "scenes": scenes_out, "aggregate": agg, "wall": wall, "stability": stab}, f, default=to_json)
    with open(os.path.join(args.out_dir, "class_harness_results.md"), "w") as f:
        f.write(markdown(agg, wall, stab, meta))
    print("done")


if __name__ == "__main__":
    main()
