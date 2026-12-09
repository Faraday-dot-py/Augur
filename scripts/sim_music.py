import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, lfilter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

SOLID, GAS, STAR = 0, 1, 2
CONTACT_RANGE = 2 * 0.25 + 0.1
MODES = np.array([[0, 1, 3, 5, 7, 8, 10], [0, 2, 3, 5, 7, 8, 10], [0, 2, 3, 5, 7, 9, 10],
                  [0, 2, 4, 5, 7, 9, 10], [0, 2, 4, 5, 7, 9, 11]])
ROOT_MIDI = 45
AXES = ["harmony", "activity", "airiness", "layers", "width"]
LAYERS = ["drone", "bass", "pulse", "arpeggio", "bell"]
GAS_H = 1.5
CORE_NEIGHBOURS = 100
MARKER_ON = 100
MARKER_REARM = 50
MARKER_GAP_S = 20.0
CUE_DB = -6.0
EVENT_Z = 3.0
EVENT_GAP_S = 10.0
DIP_S = 0.4
KINDS = ["density-spike", "ejection-burst", "clump-formation", "clump-merger", "core-collapse-onset"]
SCENE_KINDS = {"calm-drift": [], "gathering": ["clump-formation", "clump-merger"],
               "collapse": ["core-collapse-onset", "density-spike"], "ejection-scatter": ["ejection-burst"],
               "neutral": []}
SCENES = list(SCENE_KINDS)
SCENE_PRESETS = {
    "calm-drift": dict(mode=1, tempo=0.95, air=0.7, mult=dict(drone=1.5, bass=0.5, pulse=0.2, arpeggio=0.2, bell=1.5)),
    "gathering": dict(mode=2, tempo=1.0, air=0.5, mult=dict(drone=1.2, bass=1.2, pulse=1.0, arpeggio=0.8, bell=0.6)),
    "collapse": dict(mode=0, tempo=1.05, air=0.1, mult=dict(drone=1.0, bass=1.8, pulse=1.5, arpeggio=0.3, bell=0.3)),
    "ejection-scatter": dict(mode=3, tempo=1.05, air=0.9, mult=dict(drone=0.5, bass=0.5, pulse=1.2, arpeggio=1.8, bell=1.2)),
    "neutral": dict(mode=2, tempo=1.0, air=0.5, mult=dict(drone=1, bass=1, pulse=1, arpeggio=1, bell=1)),
}
CALM_SCALE = 0.35
NEUTRAL_FLOOR = 0.2
SCENE_MARGIN = 0.1
LAYER_GAIN = {"drone": 0.5, "bass": 0.6, "pulse": 0.35, "arpeggio": 0.3, "bell": 0.3, "swell": 0.7, "marker_bell": 0.8,
              "riser": 0.7, "impact_density": 0.9, "impact_ejection": 0.6, "body": 0.5}
LAYER_DECAY = {"drone": 1e9, "bass": 0.6, "pulse": 0.15, "arpeggio": 0.3, "bell": 1.5, "swell": 1e9, "marker_bell": 3.0, "riser": 1e9,
               "impact_density": 1.5, "impact_ejection": 0.4, "body": 0.5}
LAYER_ATTACK = {"drone": 0.8, "bass": 0.02, "pulse": 0.005, "arpeggio": 0.01, "bell": 0.005, "swell": 2.5, "marker_bell": 0.005, "riser": 1e-3,
                "impact_density": 0.005, "impact_ejection": 0.002, "body": 0.01}
BPM = 80
SR = 44100
FREEZE_TOL = 1e-3
SILENCE_DB = -60.0


def log(tag, msg):
    print(f"{time.strftime('%H:%M:%S')} {tag} {msg}", flush=True)


def contact_components(pos):
    n = len(pos)
    touching = np.zeros(n, bool)
    if n < 2:
        return touching, 0
    pairs = cKDTree(pos).query_pairs(CONTACT_RANGE, output_type="ndarray")
    touching[pairs.ravel()] = True
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return touching, int((sizes >= 2).sum())


def solid_contact_fraction(pos):
    if len(pos) < 2:
        return 0.0
    return contact_components(pos)[0].mean()


def raw_series(P, alive, typ):
    n = len(P)
    raw = {k: np.zeros(n) for k in AXES}
    light = typ < STAR
    for f in range(n):
        solid = P[f][alive[f] & (typ == SOLID)]
        touching, count = contact_components(solid)
        raw["harmony"][f] = touching.mean() if len(solid) else 0.0
        raw["layers"][f] = np.log1p(count)
        pos = P[f][alive[f] & light]
        rms = np.sqrt(((pos - pos.mean(axis=0)) ** 2).sum(axis=1).mean()) if len(pos) else 1.0
        raw["airiness"][f] = rms
        raw["width"][f] = pos[:, 0].std() if len(pos) else 0.0
        if f:
            both = alive[f] & alive[f - 1] & light
            raw["activity"][f] = np.linalg.norm(P[f][both] - P[f - 1][both], axis=1).mean() if both.any() else 0.0
    raw["activity"][0] = raw["activity"][1] if n > 1 else 0.0
    return raw


def core_count_series(P, alive, typ):
    out = np.zeros(len(P))
    for f in range(len(P)):
        gas = P[f][alive[f] & (typ == GAS)]
        if len(gas) > 1:
            n = cKDTree(gas).query_ball_point(gas, GAS_H, return_length=True) - 1
            out[f] = (n > CORE_NEIGHBOURS).sum()
    return out


def ejection_series(P, alive, typ):
    out = np.zeros(len(P))
    for f in range(1, len(P)):
        m = alive[f] & alive[f - 1] & (typ < STAR)
        if m.sum() < 2:
            continue
        com = P[f][m].mean(axis=0)
        out[f] = np.percentile(np.linalg.norm(P[f][m] - com, axis=1) - np.linalg.norm(P[f - 1][m] - com, axis=1), 99)
    return out


def detect_onsets(series, min_gap):
    x = np.asarray(series, float)
    span = x.max() - x.min()
    if len(x) < 4 or span < FREEZE_TOL:
        return []
    s = uniform_filter1d(x, 3, mode="nearest")
    dx = np.diff(s, prepend=2 * s[0] - s[1])
    med = np.median(dx)
    scale = max(1.4826 * np.median(np.abs(dx - med)), 1e-3 * span)
    z = (dx - med) / scale
    onsets, last = [], -min_gap
    for i in np.where(z > EVENT_Z)[0]:
        if i - last >= min_gap:
            onsets.append((int(i), float(z[i])))
            last = i
    return onsets


def detect_events(core, ejection, saved_fps, min_gap_s=EVENT_GAP_S):
    gap = max(1, round(min_gap_s * saved_fps))
    events = []
    for kind, series in (("density-spike", core), ("ejection-burst", ejection)):
        found = detect_onsets(series, gap)
        if found:
            ranks = rankdata([z for _, z in found]) / len(found)
            events += [(f / saved_fps, kind, float(r)) for (f, _), r in zip(found, ranks)]
    return sorted(events)


def event_strengths(events, n_frames, saved_fps, tau_s=2.0):
    out = {k: np.zeros(n_frames) for k in KINDS}
    x = np.arange(n_frames)
    for t, kind, strength in events:
        out[kind] = np.maximum(out[kind], strength * np.exp(-np.abs(x - t * saved_fps) / (tau_s * saved_fps)))
    return out


def load_events(events_json, strengths_npz, saved_fps, n_frames=None):
    with open(events_json) as fh:
        events = sorted((e["frame"] / saved_fps, e["kind"], float(e["strength"])) for e in json.load(fh))
    d = np.load(strengths_npz)
    strengths = {k: np.asarray(d[k], float) if k in d.files else np.zeros(len(d[d.files[0]])) for k in KINDS}
    check_strengths(strengths, events)
    if n_frames is not None:
        check_scene_length(strengths, n_frames)
    unknown = {k for _, k, _ in events} - set(KINDS)
    if unknown:
        raise ValueError(f"unknown event kinds {sorted(unknown)}")
    return events, strengths


def check_strengths(strengths, events=()):
    values = [s_ for v in strengths.values() for s_ in (v.min(), v.max())] + [e[2] for e in events]
    if min(values) < 0 or max(values) > 1:
        raise ValueError("event strengths must lie in 0..1")


def scene_strengths(strengths):
    n = len(next(iter(strengths.values())))
    out = np.zeros((len(SCENES), n))
    for i, name in enumerate(SCENES):
        kinds = SCENE_KINDS[name]
        if kinds:
            out[i] = np.max([strengths[k] for k in kinds], axis=0)
    out[SCENES.index("calm-drift")] = CALM_SCALE * (1 - np.max([strengths[k] for k in KINDS], axis=0))
    out[SCENES.index("neutral")] = NEUTRAL_FLOOR
    return out


def select_scene(scores, hold=2, margin=SCENE_MARGIN):
    check_strengths({"s": scores})
    state = SCENES.index("neutral")
    pending = 0
    scene, blend = np.zeros(scores.shape[1], int), np.zeros(scores.shape[1])
    for i in range(scores.shape[1]):
        cand = int(np.argmax(scores[:, i]))
        wins = cand != state and scores[cand, i] > scores[state, i] + margin
        pending = pending + 1 if wins else 0
        if pending >= hold:
            state, pending = cand, 0
        scene[i] = state
        blend[i] = 0.0 if SCENES[state] == "neutral" else scores[state, i]
    return scene, blend


def marker_times(count, fps):
    times, armed, last = [], True, -MARKER_GAP_S
    for i, c in enumerate(count):
        t = i / fps
        if c < MARKER_REARM:
            armed = True
        if armed and c > MARKER_ON and t - last >= MARKER_GAP_S:
            times.append(t)
            armed, last = False, t
    return times


def rank_normalise(x, window_frac=0.05):
    n = len(x)
    smooth = uniform_filter1d(np.asarray(x, float), max(1, round(window_frac * n)), mode="nearest")
    lo, hi = np.percentile(smooth, [5, 95])
    if n < 2 or hi - lo < FREEZE_TOL * max(abs(np.median(smooth)), 1e-12):
        return np.full(n, 0.5), True
    return (rankdata(smooth) - 1) / (n - 1), False


def axes_from_run(P, alive, typ):
    out = {}
    frozen = []
    for k, v in raw_series(P, alive, typ).items():
        out[k], was_frozen = rank_normalise(v)
        if was_frozen:
            frozen.append(k)
    return out, frozen


def interpolate_index(index, factor):
    n = len(index)
    return np.interp(np.arange((n - 1) * factor + 1) / factor, np.arange(n), index)


def hysteresis(x, n, margin=0.05, hold=2):
    x = np.asarray(x)
    state = min(int(x[0] * n), n - 1)
    out = np.zeros(len(x), int)
    pending, last = 0, 0
    for i, v in enumerate(x):
        up = state < n - 1 and v >= (state + 1) / n + margin
        down = state > 0 and v < state / n - margin
        direction = 1 if up else -1 if down else 0
        pending = pending + 1 if direction and direction == last else int(bool(direction))
        last = direction
        if pending >= hold:
            state += 1 if up else -1
            pending = 0
        out[i] = state
    return out


def quantise_degree(degree, mode):
    degree = np.asarray(degree)
    return ROOT_MIDI + 12 * (degree // 7) + MODES[mode][degree % 7]


def fragment_bank(seed=4738):
    rng = np.random.default_rng(seed)
    bank = {k: [] for k in LAYERS}
    for _ in range(6):
        degrees = rng.choice([0, 4, 8], size=rng.integers(1, 4), replace=False)
        bars = int(rng.integers(2, 5))
        bank["drone"].append((bars, [(0.0, int(d) - 7, 4.0 * bars) for d in degrees]))
    for _ in range(4):
        bars = int(rng.integers(1, 3))
        bank["bass"].append((bars, [(0.0, -7, 2.0 * bars)]))
    for _ in range(8):
        steps = rng.choice(16, size=rng.integers(2, 5), replace=False)
        bank["pulse"].append((1, [(0.25 * int(s), int(rng.choice([0, 4])), 0.25) for s in sorted(steps)]))
    for _ in range(10):
        length = int(rng.integers(4, 9))
        stride = int(rng.integers(1, 3))
        contour = rng.choice(["rising", "falling", "arch"])
        seq = np.arange(length) * stride
        if contour == "falling":
            seq = seq[::-1]
        elif contour == "arch":
            seq = np.minimum(seq, seq[::-1])
        bank["arpeggio"].append((1, [(4.0 * i / length, int(d) + 7, 4.0 / length) for i, d in enumerate(seq)]))
    for _ in range(12):
        count = int(rng.integers(1, 4))
        offsets = np.sort(rng.choice(8, size=count, replace=False))
        bank["bell"].append((2, [(float(o), int(rng.integers(10, 17)), 4.0) for o in offsets]))
    return bank


def pick_fragment(bank_layer, activity, rng):
    size = np.array([len(f[1]) for f in bank_layer], float)
    rank = (rankdata(size) - 1) / max(len(size) - 1, 1)
    w = np.exp(-3 * np.abs(rank - activity))
    return bank_layer[rng.choice(len(bank_layer), p=w / w.sum())]


def layer_probability(layer, a):
    return {
        "drone": 0.3 + 0.6 * a["layers"],
        "bass": 0.2 + 0.6 * a["layers"],
        "pulse": 0.1 + 0.8 * a["activity"],
        "arpeggio": 0.9 * a["harmony"] * a["activity"],
        "bell": 0.1 + 0.6 * (1 - a["activity"]),
    }[layer]


def tempo_factor(activity, preset=None, blend=0.0):
    bias = 1 + blend * (preset["tempo"] - 1) if preset else 1.0
    return float(np.clip((0.9 + 0.2 * activity) * bias, 0.9, 1.1))


def note_events(axes, fps, seed=4738, bpm=BPM, core=None, cues=(), lookahead=2.0, scenes=None):
    rng = np.random.default_rng(seed)
    bank = fragment_bank(seed)
    n = len(axes["harmony"])
    duration = n / fps
    at = lambda k, t: float(axes[k][min(int(t * fps), n - 1)])
    novelty = np.abs(np.diff(axes["harmony"], prepend=axes["harmony"][0])) + \
        np.abs(np.diff(axes["activity"], prepend=axes["activity"][0]))
    novelty = uniform_filter1d(novelty, max(1, round(0.05 * n)), mode="nearest")
    novelty = novelty / max(novelty.max(), 1e-12)
    scene_at = lambda t: scene_preset(scenes, min(int(t * fps), n - 1)) if scenes is not None else (None, 0.0)
    def tempo_at(t):
        preset, blend = scene_at(t)
        return tempo_factor(at("activity", t), preset, blend)

    bars, t = [], 0.0
    while t < duration:
        bars.append(t)
        t += 4 * 60.0 / (bpm * tempo_at(t))
    bars = np.array(bars)
    idx = np.minimum((bars * fps).astype(int), n - 1)
    mode = hysteresis(axes["harmony"][idx], 5)
    cap = hysteresis(axes["layers"][idx], 5) + 1
    playing_until = {k: 0 for k in LAYERS}
    free_at = {k: 0 for k in LAYERS}
    events = []
    for b, start in enumerate(bars):
        a = {k: at(k, start) for k in AXES}
        preset, blend = scene_at(start)
        mult = {k: 1.0 for k in LAYERS}
        if preset:
            a["airiness"] = (1 - blend) * a["airiness"] + blend * preset["air"]
            mult = {k: (1 - blend) + blend * v for k, v in preset["mult"].items()}
            mode[b] = int(round((1 - blend) * mode[b] + blend * preset["mode"]))
        beat = 4 * 60.0 / (bpm * tempo_at(start)) / 4
        active = sum(playing_until[k] > b for k in LAYERS)
        for layer in LAYERS:
            if free_at[layer] > b or active >= cap[b]:
                continue
            if rng.random() >= min(1.0, mult[layer] * layer_probability(layer, a)):
                continue
            length, notes = pick_fragment(bank[layer], a["activity"], rng)
            cooldown = int(rng.integers(0, round(4 * (1 - a["activity"])) + 2))
            playing_until[layer] = b + length
            free_at[layer] = b + length + cooldown
            active += 1
            pan_base = rng.uniform(-1, 1)
            lift = 0 if layer == "bass" else 12 * (int(min(a["airiness"] * 3, 2.99)) - 1)
            for off, degree, dur in notes:
                t0 = start + off * beat
                if t0 >= duration:
                    continue
                m = at("layers", t0)
                db = -24 + 18 * m + 3 * float(novelty[min(int(t0 * fps), n - 1)])
                events.append((t0, dur * beat, int(quantise_degree(degree, mode[b])) + lift,
                               LAYER_GAIN[layer] * 10 ** (db / 20) * (2 - a["airiness"] if layer == "bass" else 1),
                               layer, pan_base * at("width", t0), a["airiness"]))
    if lookahead <= DIP_S:
        raise ValueError(f"lookahead must exceed the {DIP_S} s dip")
    if core is not None:
        for t0 in marker_times(core, fps):
            gain = 10 ** (CUE_DB / 20)
            events.append((t0, 3.0, ROOT_MIDI, gain * LAYER_GAIN["swell"], "swell", 0.0, 0.5))
            events.append((t0 + 3.0, 4.0, ROOT_MIDI - 24, gain * LAYER_GAIN["marker_bell"], "marker_bell", 0.0, 0.5))
    for t0, kind, strength in cues:
        if kind not in ("density-spike", "core-collapse-onset", "ejection-burst"):
            continue
        gain = 10 ** (CUE_DB / 20) * (0.5 + 0.5 * strength)
        rise = max(lookahead - DIP_S, 0.1)
        start = max(t0 - lookahead, 0.0)
        events = [e for e in events if e[4] not in LAYERS or not (t0 - DIP_S <= e[0] < t0)]
        events.append((start, min(rise, t0 - start), ROOT_MIDI + 12, gain * LAYER_GAIN["riser"], "riser", 0.0, 0.5))
        if kind != "ejection-burst":
            events.append((t0, 3.0, ROOT_MIDI - 24, gain * LAYER_GAIN["impact_density"], "impact_density", 0.0, 0.3))
        else:
            events.append((t0, 1.0, ROOT_MIDI + 24, gain * LAYER_GAIN["impact_ejection"], "impact_ejection", 0.0, 0.9))
    return events


def check_scene_length(strengths, n_frames):
    if any(len(v) != n_frames for v in strengths.values()):
        raise ValueError("strength table length differs from the run")


def scene_preset(scenes, i):
    scene, blend = scenes
    return SCENE_PRESETS[SCENES[scene[i]]], float(blend[i])


def classic_note(layer, freq, dur, bright, sr, n):
    release = 0.15
    t = np.arange(n) / sr
    attack = dur if layer == "riser" else LAYER_ATTACK[layer]
    env = np.minimum(t / attack, 1.0) ** (2 if layer == "riser" else 1) * np.exp(-t / LAYER_DECAY[layer])
    env = env * np.clip((dur + release - t) / release, 0.0, 1.0)
    roll = 0.15 + 0.6 * bright
    if layer == "riser":
        roll = 0.1 + 0.7 * np.minimum(t / dur, 1.0)
    if layer in ("swell", "riser"):
        phase = 2 * np.pi * np.cumsum(freq * 2 ** (t / dur).clip(max=1.0)) / sr
    else:
        phase = 2 * np.pi * freq * t
    voice = sum(roll ** k * np.sin((k + 1) * phase) for k in range(6) if freq * (k + 1) < sr / 2)
    return env * voice


def render(events, sr, duration, synth="classic", seed=4738):
    if synth == "modern":
        return normalise_loudness(render_modern(events, sr, duration, seed), sr)
    out = np.zeros((int(round(duration * sr)), 2))
    for start, dur, midi, vel, layer, pan, bright in events:
        s = int(start * sr)
        if s >= len(out):
            continue
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        n = min(int((dur + 0.15) * sr), len(out) - s)
        mono = vel * classic_note(layer, freq, dur, bright, sr, n)
        angle = (pan + 1) * np.pi / 4
        out[s:s + n, 0] += mono * np.cos(angle)
        out[s:s + n, 1] += mono * np.sin(angle)
    return normalise_loudness(out, sr)


def polyblep_saw(freq, sr, phase0=0.0):
    dt = np.broadcast_to(np.asarray(freq, float) / sr, np.shape(freq)).astype(float)
    ph = (phase0 + np.cumsum(dt)) % 1.0
    saw = 2 * ph - 1
    low = ph < dt
    high = ph > 1 - dt
    x = np.where(low, ph / np.maximum(dt, 1e-12), 0.0)
    y = np.where(high, (ph - 1) / np.maximum(dt, 1e-12), 0.0)
    return saw - np.where(low, 2 * x - x * x - 1, 0.0) - np.where(high, y * y + 2 * y + 1, 0.0)


def resonant_lowpass(x, cutoff, q, sr, block=256):
    cut = np.broadcast_to(np.asarray(cutoff, float), x.shape)
    out = np.empty_like(x)
    zi = np.zeros(2)
    for i in range(0, len(x), block):
        fc = float(np.clip(cut[i:i + block].mean(), 40.0, 0.45 * sr))
        w0 = 2 * np.pi * fc / sr
        alpha = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2]) / (1 + alpha)
        a = np.array([1.0, -2 * c / (1 + alpha), (1 - alpha) / (1 + alpha)])
        out[i:i + block], zi = lfilter(b, a, x[i:i + block], zi=zi)
    return out


def pad_saw_count(bright):
    return 3 + int(round(4 * (1 - bright)))


def modern_note(layer, freq, dur, bright, sr, n, vib=0.0):
    t = np.arange(n) / sr
    release = 0.15
    env = np.minimum(t / LAYER_ATTACK[layer], 1.0) * np.exp(-t / LAYER_DECAY[layer])
    env = env * np.clip((dur + release - t) / release, 0.0, 1.0)
    f = freq * 2 ** (25 * vib / 1200 * np.sin(2 * np.pi * 5.5 * t)) if vib else np.full(n, freq)
    if layer == "drone":
        count = pad_saw_count(bright)
        cents = np.linspace(-1, 1, count) * 12
        saws = sum(polyblep_saw(f * 2 ** (c / 1200), sr, 0.37 * i) for i, c in enumerate(cents)) / np.sqrt(count)
        return env * resonant_lowpass(saws, 250 + 4500 * bright ** 2, 1.2, sr)
    if layer == "bass":
        drive = 1.5 + 2 * (1 - bright)
        sub = np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / sr)
        return env * np.tanh(drive * sub) / np.tanh(drive)
    if layer in ("pulse", "arpeggio", "body"):
        saws = (polyblep_saw(f * 2 ** (-7 / 1200), sr) + polyblep_saw(f * 2 ** (7 / 1200), sr, 0.5)) / 2
        return env * resonant_lowpass(saws, (400 + 3500 * bright) * (1 + 5 * np.exp(-t / 0.06)), 3.0, sr)
    if layer in ("bell", "marker_bell"):
        index = np.minimum(3.0, max((0.45 * sr / freq - 1) / 3.5, 0.0)) * np.exp(-t / 0.8)
        return env * np.sin(2 * np.pi * np.cumsum(f) / sr + index * np.sin(2 * np.pi * np.cumsum(3.5 * f) / sr))
    return None


def ping_pong(bus, sr, delay_s=0.5625, feedback=0.35):
    d = int(delay_s * sr)
    mono = bus.sum(axis=1)
    wet = np.zeros_like(bus)
    for i in range(d, len(bus), d):
        prev = slice(i - d, i)
        size = min(d, len(bus) - i)
        wet[i:i + size, 0] = mono[prev][:size] + feedback * wet[prev, 1][:size]
        wet[i:i + size, 1] = feedback * wet[prev, 0][:size]
    return wet


def reverb_tail(bus, sr, seed=4738, rt=2.0):
    rng = np.random.default_rng(seed)
    n = int(rt * sr)
    ir = rng.normal(size=(n, 2)) * np.exp(-6.9 * np.arange(n) / sr / rt)[:, None] / np.sqrt(sr * 0.05)
    return np.stack([fftconvolve(bus[:, c], ir[:, c])[:len(bus)] for c in range(2)], axis=1)


def render_modern(events, sr, duration, seed=4738):
    n_out = int(round(duration * sr))
    dry, verb, echo = (np.zeros((n_out, 2)) for _ in range(3))
    for ev in events:
        start, dur, midi, vel, layer, pan, bright = ev[:7]
        s = int(start * sr)
        if s >= n_out:
            continue
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        n = min(int((dur + 0.15) * sr), n_out - s)
        mono = modern_note(layer, freq, dur, bright, sr, n, ev[7] if len(ev) > 7 else 0.0)
        if mono is None:
            mono = classic_note(layer, freq, dur, bright, sr, n)
        mono = vel * mono
        send = ev[8] if len(ev) > 8 else bright
        angle = (pan + 1) * np.pi / 4
        pan_gain = np.array([np.cos(angle), np.sin(angle)])
        delay_send = 0.3 if layer in ("pulse", "arpeggio", "bell", "body") else 0.0
        for bus, amount in ((dry, 1.0), (verb, 0.15 + 0.55 * send), (echo, delay_send)):
            if amount:
                bus[s:s + n] += amount * mono[:, None] * pan_gain
    return dry + 0.8 * reverb_tail(verb, sr, seed) + ping_pong(echo, sr)


def block_db(audio, sr, block=1.0):
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    size = int(block * sr)
    blocks = mono[:len(mono) // size * size].reshape(-1, size)
    return 10 * np.log10(np.maximum((blocks ** 2).mean(axis=1), 1e-12))


def normalise_loudness(audio, sr, target_db=-20.0, peak=0.95):
    db = block_db(audio, sr)
    gated = db[db > db.max() - 30]
    if len(gated) == 0:
        return audio
    gain = 10 ** ((target_db - 10 * np.log10(np.mean(10 ** (gated / 10)))) / 20)
    return audio * min(gain, peak / max(np.abs(audio).max(), 1e-12))


def loudness_range_db(audio, sr):
    db = block_db(audio, sr)
    db = np.sort(db[db > SILENCE_DB])
    k = max(1, len(db) // 10)
    return float(db[-k:].mean() - db[:k].mean())


def write_wav(path, audio, sr):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def media_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def mux(video, wav, out):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav), "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(out)], check=True)


def tick_of(path):
    m = re.findall(r"\d+", Path(path).name)
    return int(m[-1]) if m else 0


def expand_sources(patterns):
    paths = sorted({p for pat in patterns for p in (glob.glob(pat) or [pat])}, key=tick_of)
    return paths


def load_run(paths):
    runs = []
    for path in paths:
        d = np.load(path)
        runs.append((d["P"], d["alive"], d["typ"]))
    P, alive, typ = runs[0]
    how = "single file"
    for P2, alive2, typ2 in runs[1:]:
        if not np.array_equal(typ, typ2) or P2.shape[1] != P.shape[1]:
            raise ValueError("snapshots differ in particle set")
        cumulative = len(P2) >= len(P) and np.array_equal(P2[:len(P)], P)
        if cumulative:
            P, alive, how = P2, alive2, "cumulative, latest file used"
        else:
            P, alive, how = np.concatenate([P, P2]), np.concatenate([alive, alive2]), "concatenated"
    return P, alive, typ, how


def step(name, fn):
    log("START", name)
    try:
        result = fn()
    except Exception as e:
        log("FAIL", f"{name}: {e}")
        sys.exit(1)
    log("DONE", name)
    return result


def report(axes, frozen, audio, sr, core, fps):
    n = len(axes["harmony"])
    q = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    for k in AXES:
        log("INFO", f"{k} at saved frames {' '.join(f'{i}:{axes[k][i]:.3f}' for i in q)}"
            f" bins {np.bincount(np.minimum((axes[k] * 5).astype(int), 4), minlength=5) / n}")
    rho = spearmanr(np.array([axes[k] for k in AXES]), axis=1)[0]
    log("INFO", "spearman " + str(np.round(rho, 2).tolist()))
    cq = [0, len(core) // 4, len(core) // 2, 3 * len(core) // 4, len(core) - 1]
    log("INFO", "gas core count at video frames " + " ".join(f"{i}:{core[i]:.0f}" for i in cq))
    log("INFO", "marker times s " + str([round(t, 3) for t in marker_times(core, fps)]))
    log("INFO", f"frozen axes {frozen}; loudness range {loudness_range_db(audio, sr):.1f} dB"
        f" over blocks above {SILENCE_DB:.0f} dB, silent block fraction {(block_db(audio, sr) <= SILENCE_DB).mean():.2f}")


def main():
    ap = argparse.ArgumentParser(description="Offline two-pass sonification: axes and cues are computed from the whole run, so the generator reads future frames to anticipate events. It is not a predictor and cannot be used live.")
    ap.add_argument("--src", required=True, action="append")
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--fps", type=float, default=40)
    ap.add_argument("--seed", type=int, default=4738)
    ap.add_argument("--interp", type=int, default=5)
    ap.add_argument("--events-json")
    ap.add_argument("--events-npz")
    ap.add_argument("--synth", choices=["classic", "modern"], default="classic", help="note synthesis: classic additive or modern band-limited saws, FM bells, filters, delay and reverb")
    ap.add_argument("--bodies", action="store_true", help="add the seven-largest-bodies voice layer")
    ap.add_argument("--bodies-json", help="write the body tracker summary here")
    ap.add_argument("--lookahead-seconds", type=float, default=2.0, help="riser lead time before detected events")
    a = ap.parse_args()
    if bool(a.video) != bool(a.out):
        ap.error("--video and --out go together")
    if a.video and not shutil.which("ffmpeg"):
        ap.error("ffmpeg not found")

    paths = expand_sources(a.src)
    P, alive, typ, how = step("load", lambda: load_run(paths))
    log("INFO", f"{len(paths)} snapshot files, {len(P)} saved frames ({how})")
    saved, frozen = step("axes", lambda: axes_from_run(P, alive, typ))
    axes = {k: interpolate_index(v, a.interp) for k, v in saved.items()}
    duration = len(axes["harmony"]) / a.fps
    core_saved = core_count_series(P, alive, typ)
    core = interpolate_index(core_saved, a.interp)
    saved_fps = a.fps / a.interp
    if a.events_json and a.events_npz:
        cues, strengths = step("load events", lambda: load_events(a.events_json, a.events_npz, saved_fps, len(P)))
    else:
        cues = step("detect events", lambda: detect_events(core_saved, ejection_series(P, alive, typ), saved_fps))
        strengths = event_strengths(cues, len(P), saved_fps)
    check_scene_length(strengths, len(P))
    scene, blend = select_scene(scene_strengths({k: interpolate_index(v, a.interp) for k, v in strengths.items()}),
                                hold=round(a.fps))
    occupancy = {name: round(float((scene == i).mean()), 3) for i, name in enumerate(SCENES)}
    log("INFO", f"scene occupancy {occupancy}, mean blend {blend.mean():.3f}")
    per_min = len(cues) / (duration / 60)
    log("INFO", f"{len(cues)} events, {per_min:.1f} per minute" + (" (above 12 per minute: threshold too loose)" if per_min > 12 else ""))
    for t, kind, z in cues:
        log("INFO", f"event {kind} at {t:.3f} s (video frame {round(t * a.fps)}), strength {z:.2f}")
    events = step("note events", lambda: note_events(axes, a.fps, a.seed, core=core, cues=cues, lookahead=a.lookahead_seconds,
                                                       scenes=(scene, blend)))
    log("INFO", f"{len(events)} events, {duration:.3f} s")
    audio = step("render", lambda: render(events, SR, duration, a.synth, a.seed))
    if a.bodies:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts import sim_bodies
        analysis = step("bodies", lambda: sim_bodies.analyse(P, alive, typ, saved_fps=saved_fps))
        info = sim_bodies.summary(analysis, saved_fps, len(P) / saved_fps)
        sim_bodies.report(analysis, info, saved_fps)
        layer, voice_events, bars = step("body voices", lambda: sim_bodies.body_audio(analysis, a.fps, a.interp, SR, duration, a.seed, synth=a.synth))
        log("INFO", f"{len(voice_events)} body notes, phrase length {bars} bar(s)")
        audio = normalise_loudness(audio + layer, SR)
        if a.bodies_json:
            params = {"link": sim_bodies.LINK, "min_neighbours": sim_bodies.MIN_NEIGHBOURS, "min_body": sim_bodies.MIN_BODY,
                      "saved_fps": saved_fps, "src": [str(p) for p in paths], "seed": a.seed, "body_notes": len(voice_events)}
            step("write bodies json", lambda: sim_bodies.save_json(a.bodies_json, info, params))
    report(saved, frozen, audio, SR, core, a.fps)
    step("write wav", lambda: write_wav(a.wav, audio, SR))
    with wave.open(a.wav) as w:
        wav_s = w.getnframes() / w.getframerate()
    if abs(wav_s - duration) > 1 / SR:
        log("FAIL", f"wav {wav_s:.3f} s vs expected {duration:.3f} s")
        sys.exit(1)
    if a.video:
        step("mux", lambda: mux(a.video, a.wav, a.out))
        vd, od = media_duration(a.video), media_duration(a.out)
        log("INFO", f"video {vd:.3f} s, wav {wav_s:.3f} s, output {od:.3f} s")
        if not Path(a.out).exists() or abs(wav_s - vd) > 1 / a.fps or abs(od - vd) > 1 / a.fps:
            log("FAIL", "duration mismatch")
            sys.exit(1)
    log("FINISHED", "ok")


if __name__ == "__main__":
    main()
