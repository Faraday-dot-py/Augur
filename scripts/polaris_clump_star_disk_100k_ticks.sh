#!/bin/bash
#SBATCH --job-name=augur-clumping-star-disk-100k-ticks
#SBATCH --qos=student-pleiades
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --dependency=afterany:20933
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --open-mode=append
#SBATCH --output=augur-clumping-star-disk-100k-ticks-%j.log
set -uo pipefail
export PYTHONUNBUFFERED=1
W=${W:-$HOME/augur-clumping-star-disk-100k-ticks}
O=results/clumping_star_disk_100k_ticks
say() { echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*"; }
if [ ! -e $W/scripts ]; then
  mkdir -p $W/scripts && cp $HOME/augur-clumping-timestep-sensitivity/scripts/{clump_run,clump_ref,clump_scenes,clump_metrics,scatter_scaling_ops}.py $W/scripts/ || { say "FAIL stage code"; exit 2; }
fi
cd $W || { say "FAIL no directory $W"; exit 2; }
export PYTHONPATH=$W
for f in scripts/clump_run.py scripts/clump_ref.py scripts/clump_scenes.py scripts/clump_metrics.py scripts/scatter_scaling_ops.py; do
  test -s $f || { say "FAIL missing $f"; exit 2; }
done
md5sum -c - <<'SUMS' || { say "FAIL code differs from the committed version"; exit 2; }
be8c8ed64b9663a80e8a2bbdaa9c0eb2  scripts/clump_run.py
9615a8dad76f5dc54c624d5e86a1f85c  scripts/clump_ref.py
dcf23e038dec5041d44bf1bc0ab8e244  scripts/clump_scenes.py
03287bbcbf40db430b84eb392ea9baa4  scripts/clump_metrics.py
3f09d45a7e160fe01b7be94bef5f070b  scripts/scatter_scaling_ops.py
SUMS
python -c "import sys, torch, numpy; import scripts.clump_run; sys.exit(not torch.cuda.is_available())" || { say "FAIL import or no GPU"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv
command -v ffmpeg > /dev/null || say "WARN no ffmpeg on $(hostname): videos must be rendered after download"
mkdir -p $O
T0=$(date +%s)
PID=
trap 'say "signal: checkpointing"; kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM
cat > snapshots.py <<'PY'
import os, sys, time, numpy as np, torch
out, step, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
done = lambda mark: os.path.exists(f"{out}/video_frames_{mark}.npz")
seen = None
while not all(done(m) for m in range(step, last + 1, step)):
    path = f"{out}/ckpt.pt"
    if os.path.exists(path) and os.path.getmtime(path) != seen:
        seen = os.path.getmtime(path)
        c = torch.load(path, map_location="cpu", weights_only=False)
        ticks = [int(t) for t in c["frames"]["tick"]]
        for mark in range(step, last + 1, step):
            if c["tick"] >= mark and not done(mark):
                keep = sum(t <= mark for t in ticks)
                tmp = f"{out}/tmp_video_frames_{mark}.npz"
                np.savez_compressed(tmp, P=torch.stack(c["frames"]["P"][:keep]).numpy(),
                                    alive=torch.stack(c["frames"]["alive"][:keep]).numpy(), typ=c["state"]["typ"].numpy())
                os.replace(tmp, f"{out}/video_frames_{mark}.npz")
                print(time.strftime("[%Y-%m-%dT%H:%M:%S]"), "DONE snapshot", mark, keep, "frames", flush=True)
        del c
    time.sleep(60)
PY
python snapshots.py $O/star_disk 20000 100000 &
SNAP=$!
say "START star_disk"
python scripts/clump_run.py --scene star_disk --n 10000 --seed 4738 --ticks 100000 --save-every 30 --ckpt-every 2000 --out $O/star_disk --resume &
PID=$!
wait $PID
RC=$?
say "total seconds $(( $(date +%s) - T0 ))"
if [ $RC -eq 0 ] && [ -s $O/star_disk/result.json ] && [ -s $O/star_disk/traj.npz ] && [ -s $O/star_disk/ckpt.pt ]; then
  for i in $(seq 20); do test -s $O/star_disk/video_frames_100000.npz && break; sleep 60; done
  kill $SNAP 2>/dev/null
  test -s $O/star_disk/video_frames_100000.npz || { say "FAIL final snapshot"; exit 1; }
  say "FINISHED star_disk ok"
else
  say "FAIL star_disk exit $RC"
  exit 1
fi
