"""Train the GNS-style message-passing baseline (model/gns_baseline.py) on the same
GPU-generated truth scenes, sampler and unrolled state loss as
scripts/train_conservative.py (1200 train / 100 val scenes, 24 steps, batch 8, grad
clip 1.0). The unroll schedule (K=1, 4, 8) switches at 20% and 60% of --epochs, which
is epochs 10 and 30 at the standard 50. Full-state checkpoint (model, optimizer, epoch,
iteration, epoch order, RNG) every epoch and on SIGTERM; --resume continues from it.

Usage: PYTHONPATH=. python3 scripts/train_gns_baseline.py --out checkpoints/gns_baseline.pt
"""
import argparse
import os
import random
import signal
import time

import numpy as np
import torch

from model.gns_baseline import GNSBaselineModel
from scripts.train_conservative import make_scenes, scene_loss

STOP = False


def on_term(signum, frame):
    global STOP
    STOP = True


def save_state(path, model, opt, flags, epoch, it, order, run, rng, args):
    state = {"model": model.state_dict(), "flags": flags, "opt": opt.state_dict(), "epoch": epoch, "it": it,
             "order": order, "run": run, "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "np_rng": np.random.get_state(), "args": vars(args)}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def unroll(epoch, epochs):
    return 1 if epoch < 0.2 * epochs else (4 if epoch < 0.6 * epochs else 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=128)
    ap.add_argument("--message-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--scenes", type=int, default=1200)
    ap.add_argument("--val-scenes", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=4738)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = args.device
    signal.signal(signal.SIGTERM, on_term)
    torch.manual_seed(args.seed)
    t0 = time.time()
    scenes = make_scenes(args.scenes, args.seed, dev)
    val = make_scenes(args.val_scenes, 9000, dev)
    print(f"generated {len(scenes)}+{len(val)} scenes in {time.time() - t0:.0f}s", flush=True)

    model = GNSBaselineModel(n=20, latent=args.latent, message_layers=args.message_layers).to(dev)
    dyn = model.dynamics
    print(f"params {sum(p.numel() for p in model.parameters())}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    flags = {"latent": args.latent, "message_layers": args.message_layers}
    rng = random.Random(args.seed + 1)
    iters = args.scenes // args.batch
    epoch0, it0, order, run = 0, 0, None, 0.0
    ckpt = args.out + ".state"
    if args.resume and os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu", weights_only=False)
        if s["flags"] != flags or s["args"]["epochs"] != args.epochs:
            raise SystemExit("checkpoint flags/epochs differ from the command line")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        epoch0, it0, order, run = s["epoch"], s["it"], s["order"], s["run"]
        rng.setstate(s["rng"])
        torch.set_rng_state(s["torch_rng"])
        if s["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(s["cuda_rng"])
        np.random.set_state(s["np_rng"])
        print(f"resumed at epoch {epoch0} iteration {it0}", flush=True)
    elif args.resume:
        print("no checkpoint, starting fresh", flush=True)

    for epoch in range(epoch0, args.epochs):
        K = unroll(epoch, args.epochs)
        scale = 0.1 if epoch >= int(0.8 * args.epochs) else 1.0
        opt.param_groups[0]["lr"] = args.lr * scale
        if order is None:
            order = list(range(len(scenes)))
            rng.shuffle(order)
        for it in range(it0, iters):
            opt.zero_grad()
            tot = 0.0
            for j in order[it * args.batch:(it + 1) * args.batch]:
                start = rng.randint(0, 24 - K)
                loss = scene_loss(model, scenes[j], start, K, 0, dev) / args.batch
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch} iteration {it}")
                loss.backward()
                tot += float(loss)
            torch.nn.utils.clip_grad_norm_(dyn.parameters(), 1.0)
            opt.step()
            run += tot
            if STOP:
                save_state(ckpt, model, opt, flags, epoch, it + 1, order, run, rng, args)
                print(f"SIGTERM: saved {ckpt} at epoch {epoch} iteration {it + 1}", flush=True)
                raise SystemExit(143)
        msg = f"epoch {epoch} K={K} loss {run / iters:.4f} t={time.time() - t0:.0f}s"
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            with torch.no_grad():
                vl = np.mean([float(scene_loss(model, s, 0, 8, 0, dev)) for s in val])
            msg += f" val8 {vl:.4f}"
        print(msg, flush=True)
        order, it0, run = None, 0, 0.0
        save_state(ckpt, model, opt, flags, epoch + 1, 0, None, 0.0, rng, args)
        torch.save({"model": model.state_dict(), "flags": flags, "opt": opt.state_dict(), "epoch": epoch}, args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
