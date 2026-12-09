#!/bin/bash
#SBATCH --job-name=augur-clumping-timestep-sensitivity-at-full-size
#SBATCH --qos=student-pleiades
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --open-mode=append
#SBATCH --output=augur-clumping-timestep-sensitivity-at-full-size-%j.log
set -uo pipefail
export PYTHONUNBUFFERED=1
W=${W:-$HOME/augur-clumping-timestep-sensitivity}
O=results/clumping_timestep_sensitivity
say() { echo "[$(date +%Y-%m-%dT%H:%M:%S)] $*"; }
if [ ! -e $W/scripts ]; then
  say "START stage code"
  mkdir -p $W/scripts && cd $W/scripts &&
  cp $HOME/augur-clumping-reference/scripts/{clump_run,clump_ref,clump_scenes,clump_metrics,scatter_scaling_ops}.py . &&
  sed -i -e 's/--speed-ratio 2 --save-every 5 --out/--speed-ratio 2 --substeps 20 --save-every 5 --out/' \
    -e 's/^from scripts import clump_ref, clump_scenes$/from scripts import clump_ref, clump_scenes, scatter_scaling_ops/' \
    -e 's/for m in (clump_ref, clump_scenes))/for m in (clump_ref, clump_scenes, scatter_scaling_ops))/' \
    -e 's/"save_every": a.save_every,$/"save_every": a.save_every, "substeps": a.substeps,/' \
    -e 's/state = step(state, p)$/state = step(state, p, substeps=a.substeps)/' \
    -e '/add_argument("--save-every"/i\    parser.add_argument("--substeps", type=int, default=20)' clump_run.py &&
  say "DONE stage code" || { say "FAIL stage code"; exit 2; }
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
FAILED=
run() {
  NAME=$1
  shift
  say "START $NAME"
  python scripts/clump_run.py --scene impact --speed-ratio 4 --n 10000 --ticks 1000 --save-every 5 --out $O/$NAME --resume "$@" &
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
for seed in 4738 4739 4740; do
  run substeps_20_seed_$seed --seed $seed --substeps 20
done
for substeps in 80 160; do
  run substeps_${substeps}_seed_4738 --seed 4738 --substeps $substeps
done
say "total seconds $(( $(date +%s) - T0 ))"
if [ -n "$FAILED" ]; then
  say "FINISHED with failures:$FAILED"
  exit 1
fi
say "FINISHED all 5 runs ok"
