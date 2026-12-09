"""Wide, slow clumping video from a run checkpoint or traj.npz: one saved frame per 1/8 s, 5x linear position interpolation, 40 fps.
Usage: python scripts/clump_render_wide_slow.py --src ckpt.pt --out videos/name.mp4 [--zoom 2.5]"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SOLID, GAS, STAR = 0, 1, 2
COLOURS = {SOLID: (230, 230, 230), GAS: (255, 140, 60), STAR: (255, 230, 90), STAR + 1: (80, 160, 255)}
OVERLAP = (230, 60, 200)
SAVED_PER_SECOND, INTERP, FPS, SIZE = 8, 5, 40, 1080


def log(message):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def load(src):
    if src.suffix == ".pt":
        import torch
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        pos = torch.stack(ckpt["frames"]["P"]).numpy()
        alive = torch.stack(ckpt["frames"]["alive"]).numpy()
        return pos, alive, ckpt["state"]["typ"].numpy(), int(ckpt["tick"])
    traj = np.load(src)
    return traj["P"], traj["alive"], traj["typ"], int(traj["tick"][-1]) if "tick" in traj.files else -1


def splat(image, pos, alive, typ, half):
    covered = {SOLID: np.zeros((SIZE, SIZE), bool), GAS: np.zeros((SIZE, SIZE), bool)}
    for kind, colour in COLOURS.items():
        xy = pos[alive & (typ == kind)]
        px = ((xy * [1, -1] / half + 1) * SIZE / 2).astype(int)
        reach = 4 if kind >= STAR else 1
        px = px[((px >= reach) & (px < SIZE - reach)).all(1)]
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                image[px[:, 1] + dy, px[:, 0] + dx] = colour
                if kind in covered:
                    covered[kind][px[:, 1] + dy, px[:, 0] + dx] = True
        if kind == GAS:
            image[covered[SOLID] & covered[GAS]] = OVERLAP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zoom", type=float, default=2.5)
    a = parser.parse_args()
    if not shutil.which("ffmpeg"):
        log("FAIL no ffmpeg")
        return 1
    log(f"START load {a.src}")
    pos, alive, typ, tick = load(a.src)
    half = a.zoom * np.abs(pos[0]).max()
    frames = (len(pos) - 1) * INTERP + 1
    log(f"DONE load {len(pos)} saved frames to tick {tick}, {frames} video frames, half-width {half:.1f}")
    log(f"START render {a.out}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp.mp4")
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    for f in range(frames):
        k, s = divmod(f, INTERP)
        w = s / INTERP
        j = min(k + 1, len(pos) - 1)
        image = np.zeros((SIZE, SIZE, 3), np.uint8)
        splat(image, (1 - w) * pos[k] + w * pos[j], alive[k] & alive[j], typ, half)
        ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        log("FAIL ffmpeg")
        return 1
    tmp.replace(a.out)
    log(f"DONE {a.out} {frames / FPS:.1f} s")
    log("FINISHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
