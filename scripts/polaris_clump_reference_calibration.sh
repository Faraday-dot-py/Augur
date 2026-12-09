#!/bin/bash
#SBATCH --job-name=augur-clumping-reference-calibration
#SBATCH --qos=student-pleiades
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --open-mode=append
#SBATCH --output=augur-clumping-reference-calibration-%j.log
# Seven n=1e4 reference runs, seed 4738. Needs scripts/{clump_run,clump_ref,clump_scenes,clump_metrics,scatter_scaling_ops}.py in $HOME/augur-clumping-reference/scripts.
# Submitting again resumes unfinished runs from ckpt.pt and skips finished ones.
set -uo pipefail
export PYTHONUNBUFFERED=1
W=${W:-$HOME/augur-clumping-reference}
O=results/clumping_reference
say() { echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*"; }
cd $W || { say "FAIL no directory $W"; exit 2; }
export PYTHONPATH=$W
for f in scripts/clump_run.py scripts/clump_ref.py scripts/clump_scenes.py scripts/clump_metrics.py scripts/scatter_scaling_ops.py; do
  test -s $f || { say "FAIL missing $f"; exit 2; }
done
md5sum scripts/clump_run.py scripts/clump_ref.py scripts/clump_scenes.py scripts/clump_metrics.py scripts/scatter_scaling_ops.py
python -c "import sys, torch, numpy; import scripts.clump_run; sys.exit(not torch.cuda.is_available())" || { say "FAIL import or no GPU"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv
command -v ffmpeg > /dev/null || say "WARN no ffmpeg on $(hostname): videos must be rendered after download"
mkdir -p $O
T0=$(date +%s)
PID=
trap 'say "signal: checkpointing"; kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM
FAILED=
run() {
  NAME=$1
  shift
  say "START $NAME"
  python scripts/clump_run.py --n 10000 --seed 4738 --out $O/$NAME --resume "$@" &
  PID=$!
  wait $PID
  RC=$?
  if [ $RC -eq 0 ] && [ -s $O/$NAME/result.json ] && [ -s $O/$NAME/traj.npz ] && [ -s $O/$NAME/ckpt.pt ]; then
    say "DONE $NAME"
  else
    say "FAIL $NAME exit $RC"
    FAILED="$FAILED $NAME"
  fi
}
for ratio in 0.5 1 2 4 6; do
  run impact_speed_ratio_$ratio --scene impact --speed-ratio $ratio --ticks 1000 --save-every 5
done
run star_disk --scene star_disk --ticks 3000 --save-every 10
run black_hole_gas --scene black_hole_gas --ticks 3000 --save-every 10
say "total seconds $(( $(date +%s) - T0 ))"
if [ -n "$FAILED" ]; then
  say "FINISHED with failures:$FAILED"
  exit 1
fi
say "FINISHED all 7 runs ok"
