import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import sim_music as sm

LINK = sm.GAS_H
MIN_NEIGHBOURS = 30
MIN_BODY = 20
VOICES = 7
METRICS = ["size", "compactness", "speed", "spin", "distance"]
RMS_FLOOR = 0.1
TICKS_PER_FRAME = 30
ABSORBED = 0.5
JACCARD = 0.5
FADE_S = 3.0
MIN_VOICE_FRAMES = 8
SLOT_DEGREES = [-7, -4, -2, 0, 2, 4, 7]
BODY_MODE = 2
STEPS_PER_BAR = 8
VIBRATO_HZ = 5.5
REVERB_S = 1.8
REVERB_MIX = 0.7
LONG_FRACTION = 0.25
SHORT_S = 1.0


def find_bodies(pos):
    n = len(pos)
    labels = np.full(n, -1)
    if n < 2:
        return labels
    tree = cKDTree(pos)
    count = tree.query_ball_point(pos, LINK, return_length=True) - 1
    core = np.where(count > MIN_NEIGHBOURS)[0]
    if len(core) < 1:
        return labels
    pairs = cKDTree(pos[core]).query_pairs(LINK, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(core), len(core)))
    _, comp = connected_components(graph, directed=False)
    labels[core] = comp
    rest = np.where(count <= MIN_NEIGHBOURS)[0]
    dist, nearest = cKDTree(pos[core]).query(pos[rest], distance_upper_bound=LINK)
    near = np.isfinite(dist)
    labels[rest[near]] = comp[nearest[near]]
    sizes = np.bincount(labels[labels >= 0], minlength=comp.max() + 1)
    labels[(labels >= 0) & (sizes[np.maximum(labels, 0)] < MIN_BODY)] = -1
    return labels


def match_identities(prev_ids, labels, prev_sizes, next_id):
    n_new = labels.max() + 1 if (labels >= 0).any() else 0
    new_sizes = np.bincount(labels[labels >= 0], minlength=n_new)
    both = (prev_ids >= 0) & (labels >= 0)
    parents = {}
    if both.any():
        pairs, overlap = np.unique(np.stack([prev_ids[both], labels[both]]), axis=1, return_counts=True)
        for (a, c), ov in zip(pairs.T, overlap):
            size_a = prev_sizes[int(a)]
            jaccard = ov / (size_a + new_sizes[c] - ov)
            if jaccard > JACCARD or ov / size_a > ABSORBED:
                parents.setdefault(int(c), []).append(int(a))
    comp_to_id, successor = {}, {}
    for c in range(n_new):
        if new_sizes[c] == 0:
            continue
        if c in parents:
            winner = min(parents[c], key=lambda a: (-prev_sizes[a], a))
            comp_to_id[c] = winner
            for a in parents[c]:
                successor[a] = c
        else:
            comp_to_id[c] = next_id
            next_id += 1
    return comp_to_id, successor, next_id


def track_bodies(P, alive, typ):
    light = typ < sm.STAR
    n_frames, n = len(P), P.shape[1]
    ids = np.full((n_frames, n), -1, np.int32)
    prev_ids = np.full(n, -1)
    prev_sizes = {}
    next_id = 0
    sizes_by_frame = []
    ends = {}
    for f in range(n_frames):
        ok = alive[f] & light
        labels = np.full(n, -1)
        labels[ok] = find_bodies(P[f][ok])
        comp_to_id, successor, next_id = match_identities(prev_ids, labels, prev_sizes, next_id)
        current = np.full(n, -1)
        for c, ident in comp_to_id.items():
            current[labels == c] = ident
        kept = {c_id for c_id in comp_to_id.values()}
        for a in prev_sizes:
            if a not in kept:
                ends[a] = (f, "merged" if a in successor else "dissolved")
        ids[f] = current
        sizes_by_frame.append({ident: int((current == ident).sum()) for ident in kept})
        prev_ids, prev_sizes = current, sizes_by_frame[-1]
    return ids, sizes_by_frame, ends


def rank_table(sizes_by_frame):
    n = len(sizes_by_frame)
    rank_ids = np.full((n, VOICES), -1)
    rank_sizes = np.zeros((n, VOICES), int)
    for f, sizes in enumerate(sizes_by_frame):
        order = sorted(sizes, key=lambda b: (-sizes[b], b))[:VOICES]
        rank_ids[f, :len(order)] = order
        rank_sizes[f, :len(order)] = [sizes[b] for b in order]
    return rank_ids, rank_sizes


def body_metrics(pos, disp, ok, com):
    centre = pos.mean(axis=0)
    rel = pos - centre
    rms = np.sqrt((rel ** 2).sum(axis=1).mean())
    out = {"size": float(len(pos)), "compactness": float(1.0 / max(rms, RMS_FLOOR)),
           "distance": float(np.linalg.norm(centre - com))}
    if ok.any():
        d = disp[ok]
        out["speed"] = float(np.linalg.norm(d, axis=1).mean())
        rel_d = d - d.mean(axis=0)
        r = rel[ok]
        out["spin"] = float((r[:, 0] * rel_d[:, 1] - r[:, 1] * rel_d[:, 0]).mean())
    else:
        out["speed"] = out["spin"] = 0.0
    return out


def rank_series(P, alive, ids, rank_ids):
    n_frames = len(P)
    out = np.full((VOICES, len(METRICS), n_frames), np.nan)
    for f in range(n_frames):
        a, b = (f - 1, f) if f else (0, 1 if n_frames > 1 else 0)
        com = P[f][alive[f]].mean(axis=0)
        for r in range(VOICES):
            body = rank_ids[f, r]
            if body < 0:
                continue
            members = np.where(ids[f] == body)[0]
            ok = alive[a][members] & alive[b][members]
            m = body_metrics(P[f][members], P[b][members] - P[a][members], ok, com)
            out[r, :, f] = [m[k] for k in METRICS]
    return out


def assign_voices(rank_ids):
    n_frames = len(rank_ids)
    slot_body = np.full((VOICES, n_frames), -1)
    holder, last_slot = {}, {}
    for f in range(n_frames):
        top = [int(b) for b in rank_ids[f] if b >= 0]
        for body in [b for b in holder if b not in top]:
            del holder[body]
        taken = set(holder.values())
        for body in top:
            if body in holder:
                continue
            slot = last_slot.get(body)
            if slot is None or slot in taken:
                slot = min(s for s in range(VOICES) if s not in taken)
            holder[body] = last_slot[body] = slot
            taken.add(slot)
        for body, slot in holder.items():
            slot_body[slot, f] = body
    spans = []
    for slot in range(VOICES):
        row = slot_body[slot]
        f = 0
        while f < n_frames:
            if row[f] < 0:
                f += 1
                continue
            g = f
            while g < n_frames and row[g] == row[f]:
                g += 1
            spans.append((slot, int(row[f]), f, g))
            f = g
    return slot_body, sorted(spans, key=lambda x: (x[2], x[0]))


def voice_series(series, rank_ids, slot_body):
    out = np.full((VOICES, len(METRICS), rank_ids.shape[0]), np.nan)
    for f in range(rank_ids.shape[0]):
        for slot in range(VOICES):
            body = slot_body[slot, f]
            if body < 0:
                continue
            r = int(np.where(rank_ids[f] == body)[0][0])
            out[slot, :, f] = series[r, :, f]
    return out


def rank_spells(rank_ids, rank, ends):
    n_frames = len(rank_ids)
    col = rank_ids[:, rank]
    spells = []
    f = 0
    while f < n_frames:
        if col[f] < 0:
            f += 1
            continue
        g = f
        while g < n_frames and col[g] == col[f]:
            g += 1
        body = int(col[f])
        end_frame, why = ends.get(body, (None, None))
        if g == n_frames:
            reason = "censored"
        else:
            reason = why if end_frame == g else "overtaken"
        spells.append({"body": body, "start": f, "frames": g - f, "reason": reason, "left_censored": f == 0})
        f = g
    return spells


def lifetime_stats(frames, ticks_per_frame=TICKS_PER_FRAME, saved_fps=8.0):
    x = np.asarray(frames, float)
    if len(x) == 0:
        return None
    return {"count": int(len(x)),
            "frames": {"mean": float(x.mean()), "median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())},
            "ticks": {"mean": float(x.mean() * ticks_per_frame), "median": float(np.median(x) * ticks_per_frame),
                      "min": float(x.min() * ticks_per_frame), "max": float(x.max() * ticks_per_frame)},
            "seconds": {"mean": float(x.mean() / saved_fps), "median": float(np.median(x) / saved_fps),
                        "min": float(x.min() / saved_fps), "max": float(x.max() / saved_fps)}}


def lifetime_table(rank_ids, ends, ticks_per_frame=TICKS_PER_FRAME, saved_fps=8.0):
    table = {}
    for rank in range(VOICES):
        spells = rank_spells(rank_ids, rank, ends)
        done = [s["frames"] for s in spells if s["reason"] != "censored"]
        table[rank + 1] = {"spells": spells, "all": lifetime_stats([s["frames"] for s in spells], ticks_per_frame, saved_fps),
                           "uncensored": lifetime_stats(done, ticks_per_frame, saved_fps),
                           "censored_at_end": len(spells) - len(done),
                           "left_censored": sum(s["left_censored"] for s in spells),
                           "reasons": {k: sum(s["reason"] == k for s in spells)
                                       for k in ("overtaken", "merged", "dissolved", "censored")}}
    return table


def phrase_bars(mean_seconds, bpm=sm.BPM):
    bar = 4 * 60.0 / bpm
    return max(1, int(round(mean_seconds / bar)))


def duration_flags(mean_seconds, run_seconds):
    flags = []
    if mean_seconds < SHORT_S:
        flags.append(f"mean lifetime {mean_seconds:.2f} s is under {SHORT_S:.0f} s")
    if mean_seconds > LONG_FRACTION * run_seconds:
        flags.append(f"mean lifetime {mean_seconds:.2f} s is over {LONG_FRACTION:.0%} of the {run_seconds:.1f} s run")
    return flags


def analyse(P, alive, typ, ticks_per_frame=TICKS_PER_FRAME, saved_fps=8.0):
    ids, sizes_by_frame, ends = track_bodies(P, alive, typ)
    rank_ids, rank_sizes = rank_table(sizes_by_frame)
    series = rank_series(P, alive, ids, rank_ids)
    slot_body, spans = assign_voices(rank_ids)
    return {"ids": ids, "sizes_by_frame": sizes_by_frame, "ends": ends, "rank_ids": rank_ids, "rank_sizes": rank_sizes,
            "rank_series": series, "slot_body": slot_body, "spans": spans,
            "voice_series": voice_series(series, rank_ids, slot_body),
            "lifetimes": lifetime_table(rank_ids, ends, ticks_per_frame, saved_fps),
            "bodies_per_frame": np.array([len(s) for s in sizes_by_frame])}


def mean_rank1_seconds(analysis, saved_fps=8.0):
    stats = analysis["lifetimes"][1]["all"]
    return stats["frames"]["mean"] / saved_fps if stats else 0.0


def normalise_pool(series):
    out = np.full_like(series, np.nan)
    for m, name in enumerate(METRICS):
        x = series[:, m, :]
        valid = ~np.isnan(x)
        if not valid.any():
            continue
        v = x[valid]
        if name == "spin":
            scale = max(np.percentile(np.abs(v), 95), 1e-12)
            out[:, m, :][valid] = np.clip(v / scale, -1, 1)
        else:
            out[:, m, :][valid] = (rankdata(v) - 1) / max(len(v) - 1, 1)
    return out


def voice_events(analysis, saved_fps, phrase_bar_count, seed=4738, bpm=sm.BPM):
    rng = np.random.default_rng(seed)
    norm = normalise_pool(analysis["voice_series"])
    bar = 4 * 60.0 / bpm
    step = bar / STEPS_PER_BAR
    events = []
    for slot, body, f0, f1 in analysis["spans"]:
        if f1 - f0 < MIN_VOICE_FRAMES:
            continue
        t_in, t_out = f0 / saved_fps, f1 / saved_fps
        at = lambda m, t: float(np.interp(t * saved_fps, np.arange(f0, f1), norm[slot, m, f0:f1]))
        b = int(np.ceil(t_in / bar))
        walk, bars_in_phrase = None, 0
        while b * bar < t_out + FADE_S:
            t_bar = b * bar
            if walk is None or bars_in_phrase == phrase_bar_count:
                walk = np.cumsum(rng.choice([-1, 0, 1, 2], size=phrase_bar_count * STEPS_PER_BAR))
                walk = walk - walk.min()
                bars_in_phrase = 0
            density = 0.15 + 0.7 * at(2, t_bar)
            for s in range(STEPS_PER_BAR):
                t0 = t_bar + s * step
                gate = rng.random()
                if gate >= density or t0 < t_in:
                    continue
                fade = min((t0 - t_in) / FADE_S, 1.0, max((t_out + FADE_S - t0) / FADE_S, 0.0))
                size, comp, spd, spin, dist = (at(m, t0) for m in range(5))
                lift = 12 * (int(dist * 3 - 1e-9) - 1)
                degree = SLOT_DEGREES[slot] + int(walk[bars_in_phrase * STEPS_PER_BAR + s]) % 5
                db = -30 + 18 * size
                events.append((t0, 1.5 * step, int(sm.quantise_degree(degree, BODY_MODE)) + lift,
                               sm.LAYER_GAIN["body"] * 10 ** (db / 20) * fade, "body",
                               float(np.clip(0.8 * spin, -1, 1)), 1.0 - comp, abs(spin), dist))
            bars_in_phrase += 1
            b += 1
    return sorted(events)


def reverb_ir(sr, rng):
    n = int(REVERB_S * sr)
    t = np.arange(n) / sr
    return rng.normal(size=(n, 2)) * np.exp(-6.9 * t / REVERB_S)[:, None] / np.sqrt(sr * 0.05)


def render_voices(events, sr, duration, seed=4738, synth="classic"):
    if synth == "modern":
        return sm.render_modern(events, sr, duration, seed)
    n_out = int(round(duration * sr))
    dry, wet = np.zeros((n_out, 2)), np.zeros((n_out, 2))
    for start, dur, midi, vel, layer, pan, bright, vib, depth in events:
        s = int(start * sr)
        if s >= n_out:
            continue
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        release = 0.15
        n = min(int((dur + release) * sr), n_out - s)
        t = np.arange(n) / sr
        env = np.minimum(t / sm.LAYER_ATTACK[layer], 1.0) * np.exp(-t / sm.LAYER_DECAY[layer])
        env = env * np.clip((dur + release - t) / release, 0.0, 1.0)
        roll = 0.15 + 0.6 * bright
        index = vib * freq * 0.0058 * 3 / VIBRATO_HZ
        phase = 2 * np.pi * freq * t + index * np.sin(2 * np.pi * VIBRATO_HZ * t)
        voice = sum(roll ** k * np.sin((k + 1) * phase) for k in range(6) if freq * (k + 1) < sr / 2)
        mono = vel * env * voice
        angle = (pan + 1) * np.pi / 4
        w = REVERB_MIX * depth
        for bus, amount in ((dry, 1 - w), (wet, w)):
            bus[s:s + n, 0] += amount * mono * np.cos(angle)
            bus[s:s + n, 1] += amount * mono * np.sin(angle)
    ir = reverb_ir(sr, np.random.default_rng(seed))
    tail = np.stack([fftconvolve(wet[:, c], ir[:, c])[:n_out] for c in range(2)], axis=1)
    return dry + tail


def body_audio(analysis, fps, interp, sr, duration, seed=4738, gain_db=-4.0, synth="classic"):
    saved_fps = fps / interp
    bars = phrase_bars(mean_rank1_seconds(analysis, saved_fps))
    events = voice_events(analysis, saved_fps, bars, seed)
    audio = render_voices(events, sr, duration, seed, synth)
    if not events:
        return audio, events, bars
    return sm.normalise_loudness(audio, sr, target_db=-20.0 + gain_db), events, bars


def fraction_with_seven(analysis):
    return float((analysis["bodies_per_frame"] >= VOICES).mean())


def summary(analysis, saved_fps, run_seconds):
    n = len(analysis["bodies_per_frame"])
    bpf = analysis["bodies_per_frame"]
    sizes = np.concatenate([list(s.values()) for s in analysis["sizes_by_frame"]] + [[0]])
    sizes = sizes[sizes > 0] if (sizes > 0).any() else sizes
    out = {"frames": n, "bodies_per_frame": {"min": int(bpf.min()), "median": float(np.median(bpf)), "max": int(bpf.max()),
                                             "at_frames": {int(i): int(bpf[i]) for i in np.linspace(0, n - 1, 9).astype(int)}},
           "fraction_frames_with_at_least_7": fraction_with_seven(analysis),
           "body_size_all_body_frames": {"p10": float(np.percentile(sizes, 10)), "median": float(np.median(sizes)),
                                         "p90": float(np.percentile(sizes, 90)), "max": int(sizes.max())},
           "distinct_identities": int(analysis["ids"].max() + 1),
           "rank_1_size_at_frames": {int(i): int(analysis["rank_sizes"][i, 0]) for i in np.linspace(0, n - 1, 9).astype(int)},
           "voice_segments": len(analysis["spans"]),
           "voice_segment_seconds": lifetime_stats([g - f for _, _, f, g in analysis["spans"]], saved_fps=saved_fps)["seconds"]
           if analysis["spans"] else None,
           "lifetimes": {r: {k: v for k, v in t.items() if k != "spells"} for r, t in analysis["lifetimes"].items()}}
    mean_s = mean_rank1_seconds(analysis, saved_fps)
    out["rank_1_mean_seconds"] = mean_s
    out["phrase_bars"] = phrase_bars(mean_s)
    out["flags"] = duration_flags(mean_s, run_seconds)
    return out


def report(analysis, info, saved_fps):
    log = sm.log
    log("INFO", f"bodies per frame min {info['bodies_per_frame']['min']} median {info['bodies_per_frame']['median']:.0f}"
        f" max {info['bodies_per_frame']['max']}; at 9 frames {info['bodies_per_frame']['at_frames']}")
    log("INFO", f"fraction of frames with at least 7 bodies {info['fraction_frames_with_at_least_7']:.3f}"
        + (" (under 0.5: the seven voices are mostly silent)" if info["fraction_frames_with_at_least_7"] < 0.5 else ""))
    log("INFO", f"body size over all body-frames {info['body_size_all_body_frames']}; rank 1 size {info['rank_1_size_at_frames']}")
    log("INFO", f"{info['distinct_identities']} distinct identities, {info['voice_segments']} voice segments, "
        f"segment seconds {info['voice_segment_seconds']}")
    for rank, t in info["lifetimes"].items():
        if not t["all"]:
            log("INFO", f"rank {rank}: no spells")
            continue
        a, u = t["all"], t["uncensored"]
        un = f"{u['frames']['mean']:.1f}" if u else "n/a"
        log("INFO", f"rank {rank}: spells {a['count']} mean {a['frames']['mean']:.1f} frames / {a['ticks']['mean']:.0f} ticks / "
            f"{a['seconds']['mean']:.2f} s, median {a['frames']['median']:.1f}, min {a['frames']['min']:.0f}, max {a['frames']['max']:.0f}"
            f" ({a['seconds']['max']:.2f} s); mean without end-censored {un} frames; censored {t['censored_at_end']};"
            f" left-censored {t['left_censored']}; ends {t['reasons']}")
    log("INFO", f"rank 1 mean lifetime {info['rank_1_mean_seconds']:.2f} s sets the phrase length: {info['phrase_bars']} bar(s) at {sm.BPM} BPM")
    for flag in info["flags"]:
        log("INFO", "FLAG " + flag)


def save_json(path, info, params):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"params": params, "summary": info}, fh, indent=1, default=float)
    if not Path(path).exists():
        raise RuntimeError("summary json not written")


def main():
    ap = argparse.ArgumentParser(description="Track the seven largest bodies in a saved run and print the rank-1 lifetime statistic.")
    ap.add_argument("--src", required=True, action="append")
    ap.add_argument("--json")
    ap.add_argument("--fps", type=float, default=40)
    ap.add_argument("--interp", type=int, default=5)
    ap.add_argument("--ticks-per-frame", type=int, default=TICKS_PER_FRAME)
    a = ap.parse_args()
    paths = sm.expand_sources(a.src)
    P, alive, typ, how = sm.step("load", lambda: sm.load_run(paths))
    sm.log("INFO", f"{len(paths)} snapshot files, {len(P)} saved frames ({how})")
    saved_fps = a.fps / a.interp
    analysis = sm.step("bodies", lambda: analyse(P, alive, typ, a.ticks_per_frame, saved_fps))
    info = summary(analysis, saved_fps, len(P) / saved_fps)
    report(analysis, info, saved_fps)
    if a.json:
        params = {"link": LINK, "min_neighbours": MIN_NEIGHBOURS, "min_body": MIN_BODY, "ticks_per_frame": a.ticks_per_frame,
                  "saved_fps": saved_fps, "src": [str(p) for p in paths]}
        sm.step("write json", lambda: save_json(a.json, info, params))
    sm.log("FINISHED", "ok")


if __name__ == "__main__":
    main()
