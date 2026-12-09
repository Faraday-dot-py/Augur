"""Event finder for clumping / star-disk sim data (frames x particles x 2 positions, alive, typ).
Usage: PYTHONPATH=. python scripts/sim_events.py --src video_frames_20000.npz --out-dir results/NAME [--video videos/NAME.mp4]
Frame i is tick i * save_every (30 in clump_run.py; confirmed against the tick array of the run checkpoint).
Strength: percentile rank (0..1) of an event's raw magnitude among all detected peaks of its kind, so each kind
spans 0..1 when it has at least FEW_EVENTS events. With 2..FEW_EVENTS-1 events strength is min-max scaled and the
kind is flagged few_events; one event gets strength 1.0 and the flag. Raw magnitude and z are kept for absolute scale."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.signal import find_peaks

SOLID, GAS, STAR = 0, 1, 2
KINDS = ("density-spike", "ejection-burst", "clump-formation", "clump-merger", "core-collapse-onset")
FEW_EVENTS = 5
SAVED_PER_SECOND = 8
VIDEO_FPS = 40
VIDEO_INTERP = 5
EVENTS_PER_MINUTE_LIMIT = 12


@dataclass
class Params:
    h: float = 1.5
    contact_range: float = 0.6
    core_neighbours: int = 100
    min_clump: int = 5
    escape_factor: float = 2.0
    smooth_sigma: float = 2.0
    z_threshold: float = 5.0
    min_gap: int = 8
    onset_gap: int = 60
    onset_min_run: int = 3
    onset_sustain: int = 10
    envelope_frames: int = 2 * SAVED_PER_SECOND
    save_every: int = 30


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def centre_of(pos, alive, typ):
    star = np.flatnonzero(alive & (typ == STAR))
    if len(star):
        return pos[star].mean(0)
    return np.median(pos[alive], axis=0)


def gas_neighbour_counts(pos, alive, typ, p):
    ids = np.flatnonzero(alive & (typ == GAS))
    if len(ids) == 0:
        return ids, np.zeros(0, int)
    counts = cKDTree(pos[ids]).query_ball_point(pos[ids], p.h, return_length=True) - 1
    return ids, counts


def solid_components(pos, alive, typ, p):
    ids = np.flatnonzero(alive & (typ == SOLID))
    if len(ids) == 0:
        return ids, np.zeros(0, int), np.zeros(0, int)
    pairs = cKDTree(pos[ids]).query_pairs(p.contact_range, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids)))
    _, labels = connected_components(graph, directed=False)
    return ids, labels, np.bincount(labels)


def compute_series(P, alive, typ, p=Params()):
    n = len(P)
    out = {k: np.zeros(n) for k in ("core_density", "solid_contact_fraction", "largest_clump_fraction",
                                    "clump_count", "p99_outward_speed", "escaping_count")}
    centres = np.array([centre_of(P[f], alive[f], typ) for f in range(n)])
    first = alive[0] & (typ != STAR)
    escape_radius = p.escape_factor * np.percentile(np.linalg.norm(P[0][first] - centres[0], axis=1), 99)
    for f in range(n):
        _, counts = gas_neighbour_counts(P[f], alive[f], typ, p)
        out["core_density"][f] = (counts > p.core_neighbours).sum()
        ids, labels, sizes = solid_components(P[f], alive[f], typ, p)
        if len(ids):
            in_contact = sizes[labels] > 1
            out["solid_contact_fraction"][f] = in_contact.mean()
            out["largest_clump_fraction"][f] = sizes.max() / len(ids)
            out["clump_count"][f] = (sizes >= p.min_clump).sum()
        dist = np.linalg.norm(P[f] - centres[f], axis=1)
        out["escaping_count"][f] = (alive[f] & (typ != STAR) & (dist > escape_radius)).sum()
        if f:
            both = alive[f] & alive[f - 1] & (typ != STAR)
            radial = P[f - 1][both] - centres[f - 1]
            unit = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
            speed = ((P[f][both] - P[f - 1][both]) * unit).sum(1)
            out["p99_outward_speed"][f] = max(np.percentile(speed, 99), 0.0) if len(speed) else 0.0
    out["escape_radius"] = escape_radius
    return out


def smooth_derivative(x, sigma):
    return gaussian_filter1d(np.asarray(x, float), sigma, order=1, mode="nearest")


def robust_z(driver):
    centre = np.median(driver)
    scale = max(1.4826 * np.median(np.abs(driver - centre)), 0.1 * driver.std(), 1e-9)
    return (driver - centre) / scale


def drivers(series, p):
    d = {name: smooth_derivative(series[name], p.smooth_sigma)
         for name in ("core_density", "escaping_count", "largest_clump_fraction", "clump_count")}
    merger = np.where(d["largest_clump_fraction"] > 0, np.maximum(-d["clump_count"], 0.0), 0.0)
    return {"density-spike": d["core_density"], "ejection-burst": d["escaping_count"],
            "clump-formation": d["largest_clump_fraction"], "clump-merger": merger,
            "core-collapse-onset": d["core_density"]}


def peak_events(driver, p):
    z = robust_z(driver)
    peaks, _ = find_peaks(z, height=p.z_threshold, distance=p.min_gap)
    return [{"frame": int(i), "raw": float(driver[i]), "z": float(z[i])} for i in peaks]


def onset_events(driver, smoothed_series, p):
    z = robust_z(driver)
    above = np.concatenate([[False], z > p.z_threshold, [False]])
    edges = np.diff(above.astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    events, last = [], -10 ** 9
    for s, e in zip(starts, ends):
        if e - s < p.onset_min_run or s - last < p.onset_gap:
            continue
        end = min(s + p.onset_sustain, len(smoothed_series) - 1)
        rise = float(smoothed_series[max(end, e - 1)] - smoothed_series[s])
        events.append({"frame": int(s), "raw": rise, "z": float(z[s:e].max())})
        last = s
    return events


def scale_strengths(raws):
    raws = np.asarray(raws, float)
    n = len(raws)
    if n == 0:
        return np.zeros(0), False
    if n < FEW_EVENTS:
        span = raws.max() - raws.min()
        return (np.ones(n) if span == 0 else (raws - raws.min()) / span), True
    order = raws.argsort(kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    for value in np.unique(raws):
        tied = raws == value
        ranks[tied] = ranks[tied].mean()
    return ranks / (n - 1), False


def involved_xy(P, alive, typ, frame, kind, p):
    pos, live = P[frame], alive[frame]
    if kind in ("density-spike", "core-collapse-onset"):
        window = range(frame, min(frame + (p.onset_sustain if kind == "core-collapse-onset" else 1), len(P)))
        best = max(window, key=lambda f: (gas_neighbour_counts(P[f], alive[f], typ, p)[1] > p.core_neighbours).sum())
        ids, counts = gas_neighbour_counts(P[best], alive[best], typ, p)
        chosen = P[best][ids[counts > p.core_neighbours]]
        if len(chosen) == 0 and len(ids):
            chosen = P[best][ids[counts >= np.sort(counts)[-min(100, len(counts))]]]
    elif kind == "ejection-burst":
        back, fwd = max(frame - 3, 0), min(frame + 3, len(P) - 1)
        c_back, c_fwd = centre_of(P[back], alive[back], typ), centre_of(P[fwd], alive[fwd], typ)
        radius = np.linalg.norm(P[fwd] - c_fwd, axis=1) - np.linalg.norm(P[back] - c_back, axis=1)
        moved = alive[back] & alive[fwd] & (typ != STAR)
        cut = np.percentile(radius[moved], 99) if moved.any() else 0
        chosen = P[frame][moved & (radius >= cut)]
    else:
        ids, labels, sizes = solid_components(pos, live, typ, p)
        chosen = pos[ids[labels == sizes.argmax()]] if len(ids) else pos[live]
    return [float(v) for v in chosen.mean(0)] if len(chosen) else [float("nan")] * 2


def find_events(P, alive, typ, series, p=Params()):
    drv = drivers(series, p)
    events = []
    for kind in KINDS:
        found = (onset_events(drv[kind], gaussian_filter1d(series["core_density"], p.smooth_sigma), p)
                 if kind == "core-collapse-onset" else peak_events(drv[kind], p))
        strength, few = scale_strengths([e["raw"] for e in found])
        for e, s in zip(found, strength):
            e.update(kind=kind, strength=float(s), few_events=few, tick=e["frame"] * p.save_every,
                     xy=involved_xy(P, alive, typ, e["frame"], kind, p))
        events += found
    return sorted(events, key=lambda e: (e["frame"], e["kind"]))


def envelopes(events, n_frames, p=Params()):
    env = {kind: np.zeros(n_frames) for kind in KINDS}
    tail = np.arange(n_frames)
    for e in events:
        after = tail - e["frame"]
        decay = np.where(after >= 0, e["strength"] * np.exp(-3.0 * after / p.envelope_frames), 0.0)
        env[e["kind"]] = np.maximum(env[e["kind"]], decay)
    return env


def summarise(events, n_frames):
    seconds = (n_frames - 1) / SAVED_PER_SECOND + 1 / VIDEO_FPS
    per_kind = {}
    for kind in KINDS:
        mine = [e for e in events if e["kind"] == kind]
        raws = [e["raw"] for e in mine]
        per_kind[kind] = {"count": len(mine), "few_events": 0 < len(mine) < FEW_EVENTS,
                          "raw_min": min(raws) if raws else None, "raw_median": float(np.median(raws)) if raws else None,
                          "raw_max": max(raws) if raws else None,
                          "strength_min": min(e["strength"] for e in mine) if mine else None,
                          "strength_max": max(e["strength"] for e in mine) if mine else None}
    per_minute = len(events) / (seconds / 60)
    return {"per_kind": per_kind, "n_events": len(events), "video_seconds": seconds, "events_per_minute": per_minute,
            "too_loose_sanity_flag": per_minute > EVENTS_PER_MINUTE_LIMIT}


def plot_series(series, events, out, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("core_density", "gas with >100 gas neighbours", ("density-spike", "core-collapse-onset")),
              ("escaping_count", "escaping particles", ("ejection-burst",)),
              ("p99_outward_speed", "p99 outward speed (units/saved frame)", ("ejection-burst",)),
              ("largest_clump_fraction", "largest solid clump fraction", ("clump-formation", "clump-merger")),
              ("clump_count", "solid clumps (>= min size)", ("clump-merger",)),
              ("solid_contact_fraction", "solid contact fraction", ())]
    colours = dict(zip(KINDS, ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#000000")))
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 2.2 * len(panels)), sharex=True)
    frames = np.arange(len(series["core_density"]))
    for ax, (name, label, kinds) in zip(axes, panels):
        ax.plot(frames, series[name], color="#444444", lw=1)
        for e in events:
            if e["kind"] in kinds:
                ax.axvline(e["frame"], color=colours[e["kind"]], lw=1.2, alpha=0.4 + 0.6 * e["strength"])
        ax.set_ylabel(label, fontsize=8)
    for kind, colour in colours.items():
        axes[0].plot([], [], color=colour, label=kind)
    axes[0].legend(fontsize=7, ncol=5, loc="upper left")
    axes[-1].set_xlabel(f"saved frame (tick = frame x {p.save_every}); line opacity = strength")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def render_marked_video(P, alive, typ, events, out, p, zoom=2.5):
    from PIL import Image, ImageDraw, ImageFont
    from scripts.clump_render_wide_slow import SIZE, splat
    half = zoom * np.abs(P[0]).max()
    frames = (len(P) - 1) * VIDEO_INTERP + 1
    colours = dict(zip(KINDS, ((255, 70, 70), (80, 160, 255), (80, 220, 90), (190, 130, 255), (255, 255, 255))))
    font = ImageFont.load_default(size=22)
    before, after = int(0.75 * VIDEO_FPS), int(2.5 * VIDEO_FPS)
    tmp = out.with_suffix(".tmp.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(VIDEO_FPS), "-i", "-", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    for v in range(frames):
        k, s = divmod(v, VIDEO_INTERP)
        w = s / VIDEO_INTERP
        j = min(k + 1, len(P) - 1)
        image = np.zeros((SIZE, SIZE, 3), np.uint8)
        splat(image, (1 - w) * P[k] + w * P[j], alive[k] & alive[j], typ, half)
        active = [e for e in events if -before <= v - e["frame"] * VIDEO_INTERP <= after]
        if active:
            pil = Image.fromarray(image)
            draw = ImageDraw.Draw(pil)
            for row, e in enumerate(active):
                colour = colours[e["kind"]]
                text = f"{e['kind']} {e['strength']:.2f}"
                draw.text((16, 16 + 28 * row), text, fill=colour, font=font)
                px = (e["xy"][0] / half + 1) * SIZE / 2
                py = (-e["xy"][1] / half + 1) * SIZE / 2
                if 0 <= px < SIZE and 0 <= py < SIZE:
                    t = (v - e["frame"] * VIDEO_INTERP + before) / (before + after)
                    r = 30 + 40 * (1 - min(max(t * 4, 0), 1))
                    draw.ellipse((px - r, py - r, px + r, py + r), outline=colour, width=3)
                    draw.text((px + r + 6, py - 11), text, fill=colour, font=font)
            image = np.asarray(pil)
        ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    tmp.replace(out)
    return frames / VIDEO_FPS


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def run(src, out_dir, video, p):
    log(f"START load {src}")
    data = np.load(src)
    P, alive, typ = data["P"], data["alive"], data["typ"]
    log(f"DONE load {P.shape} frames x particles x 2, {P.nbytes / 1e6:.0f} MB")
    log("START series")
    series = compute_series(P, alive, typ, p)
    log(f"DONE series, escape radius {series['escape_radius']:.1f}")
    log("START events")
    events = find_events(P, alive, typ, series, p)
    summary = summarise(events, len(P))
    log(f"DONE events {len(events)} ({summary['events_per_minute']:.1f} per video minute)")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = envelopes(events, len(P), p)
    (out_dir / "events.json").write_text(json.dumps(jsonable({
        "source": str(src), "params": asdict(p), "series_escape_radius": series["escape_radius"],
        "events": [{"frame": e["frame"], "tick": e["tick"], "kind": e["kind"], "raw": e["raw"], "z": e["z"],
                    "strength": e["strength"], "xy": e["xy"], "few_events": e["few_events"]} for e in events],
        "summary": summary}), indent=1))
    frames = np.arange(len(P))
    np.savez_compressed(out_dir / "per_frame_event_strength.npz", frame=frames, tick=frames * p.save_every,
                        time_s=frames / SAVED_PER_SECOND, kinds=np.array(KINDS), strength=np.stack([env[k] for k in KINDS], 1),
                        **{k: env[k] for k in KINDS}, **{"series_" + k: v for k, v in series.items() if k != "escape_radius"})
    plot_series(series, events, out_dir / "event_series_marked.png", p)
    expected = ["events.json", "per_frame_event_strength.npz", "event_series_marked.png"]
    if video:
        log(f"START video {video}")
        seconds = render_marked_video(P, alive, typ, events, video, p)
        log(f"DONE video {seconds:.1f} s")
        expected_paths = [video]
    else:
        expected_paths = []
    missing = [str(q) for q in [out_dir / n for n in expected] + expected_paths if not q.exists() or q.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"missing outputs {missing}")
    for e in events:
        log(f"event frame {e['frame']:4d} tick {e['tick']:6d} {e['kind']:20s} raw {e['raw']:10.4g} z {e['z']:7.1f} "
            f"strength {e['strength']:.2f} xy ({e['xy'][0]:.1f}, {e['xy'][1]:.1f})")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    a = parser.parse_args()
    if a.video and not shutil.which("ffmpeg"):
        log("FAIL no ffmpeg")
        return 1
    try:
        summary = run(a.src, a.out_dir, a.video, Params())
    except Exception as error:
        log(f"FAIL {type(error).__name__}: {error}")
        return 1
    if summary["too_loose_sanity_flag"]:
        log(f"SANITY thresholds too loose: {summary['events_per_minute']:.1f} events per video minute > {EVENTS_PER_MINUTE_LIMIT}")
    log("FINISHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
