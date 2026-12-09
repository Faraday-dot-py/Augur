import argparse
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

SOLID, GAS, STAR = 0, 1, 2
CONTACT_RANGE = 2 * 0.25 + 0.1
SCALE = np.array([0, 2, 3, 5, 7, 8, 10])
ROOT_MIDI = 45
LADDER = [[0], [0, 4], [0, 2, 4], [0, 2, 4, 6], [0, 2, 4, 6, 8]]
BPM = 80
SR = 44100


def log(tag, msg):
    print(f"{time.strftime('%H:%M:%S')} {tag} {msg}", flush=True)


def solid_contact_fraction(pos):
    if len(pos) < 2:
        return 0.0
    pairs = cKDTree(pos).query_pairs(CONTACT_RANGE, output_type="ndarray")
    touching = np.zeros(len(pos), bool)
    touching[pairs.ravel()] = True
    return touching.mean()


def gas_density_spread(pos):
    if len(pos) < 2:
        return 0.0
    counts = cKDTree(pos).query_ball_point(pos, 4 * CONTACT_RANGE, return_length=True)
    cv = counts.std() / counts.mean()
    return cv / (1 + cv)


def structure_index(P, alive, typ, smooth_frames=9):
    raw = np.zeros(len(P))
    for f in range(len(P)):
        solid = P[f][alive[f] & (typ == SOLID)]
        gas = P[f][alive[f] & (typ == GAS)]
        raw[f] = 0.5 * solid_contact_fraction(solid) + 0.5 * gas_density_spread(gas)
    return np.clip(uniform_filter1d(raw, smooth_frames, mode="nearest"), 0.0, 1.0)


def interpolate_index(index, factor):
    n = len(index)
    return np.interp(np.arange((n - 1) * factor + 1) / factor, np.arange(n), index)


def ladder_level(index):
    return np.minimum(np.floor(np.asarray(index) * 5).astype(int), 4)


def quantise_degree(degree):
    degree = np.asarray(degree)
    return ROOT_MIDI + 12 * (degree // 7) + SCALE[degree % 7]


def harmony_ladder(index):
    return [quantise_degree(LADDER[k]) for k in ladder_level(index)]


def rhythm_subdivision(index):
    return 2 ** np.minimum(np.floor(np.asarray(index) * 4).astype(int), 3)


def note_events(index, fps, seed=4738, bpm=BPM):
    rng = np.random.default_rng(seed)
    index = np.asarray(index)
    duration = len(index) / fps
    beat = 60.0 / bpm
    events = []
    for b in range(int(duration // beat) + 1):
        t0 = b * beat
        if t0 >= duration:
            break
        i = min(int(t0 * fps), len(index) - 1)
        tones = harmony_ladder(index[i:i + 1])[0]
        n = int(rhythm_subdivision(index[i:i + 1])[0])
        events.append((t0, beat * 1.6, int(tones[0]) - 12, 0.5, 0))
        if ladder_level(index[i]) >= 2:
            events.append((t0, beat * 0.9, int(tones[0]) - 24, 0.5, 1))
        step = beat / n
        for k in range(n):
            t = t0 + k * step
            if t >= duration:
                break
            pitch = int(tones[k % len(tones)]) + 12 * (1 + (k // len(tones)) % 2)
            vel = (0.18 if k else 0.26) * rng.uniform(0.85, 1.0)
            events.append((t, min(step * 1.5, beat), pitch, vel, 2))
    return events


def render(events, sr, duration):
    out = np.zeros(int(round(duration * sr)))
    harm = np.array([1.0, 0.5, 0.25, 0.12])
    for start, dur, midi, vel, voice in events:
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        n = int(dur * sr) + int(0.15 * sr)
        s = int(start * sr)
        if s >= len(out):
            continue
        n = min(n, len(out) - s)
        t = np.arange(n) / sr
        env = np.minimum(t / 0.008, 1.0) * np.exp(-t / (0.25 if voice == 2 else 0.9))
        env = env * np.clip((dur + 0.15 - t) / 0.15, 0.0, 1.0)
        wave_ = sum(h * np.sin(2 * np.pi * freq * (k + 1) * t) for k, h in enumerate(harm))
        out[s:s + n] += vel * env * wave_
    peak = np.abs(out).max()
    return out / peak * 0.8 if peak > 0 else out


def write_wav(path, audio, sr):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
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


def step(name, fn):
    log("START", name)
    try:
        result = fn()
    except Exception as e:
        log("FAIL", f"{name}: {e}")
        sys.exit(1)
    log("DONE", name)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--video")
    ap.add_argument("--out")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--fps", type=float, default=40)
    ap.add_argument("--seed", type=int, default=4738)
    ap.add_argument("--interp", type=int, default=5)
    a = ap.parse_args()
    if bool(a.video) != bool(a.out):
        ap.error("--video and --out go together")
    if a.video and not shutil.which("ffmpeg"):
        ap.error("ffmpeg not found")

    def load():
        d = np.load(a.src)
        return d["P"], d["alive"], d["typ"]

    P, alive, typ = step("load", load)
    saved = step("structure index", lambda: structure_index(P, alive, typ))
    q = [0, len(saved) // 4, len(saved) // 2, 3 * len(saved) // 4, len(saved) - 1]
    log("INFO", "index at saved frames " + " ".join(f"{k}:{saved[k]:.3f}" for k in q))
    index = interpolate_index(saved, a.interp)
    duration = len(index) / a.fps
    events = step("note events", lambda: note_events(index, a.fps, a.seed))
    log("INFO", f"{len(events)} events, {duration:.3f} s")
    audio = step("render", lambda: render(events, SR, duration))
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
