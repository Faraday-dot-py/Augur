#!/bin/bash
#SBATCH --job-name=augur-gns-baseline-full-fifty-epochs
#SBATCH --partition=gpu
#SBATCH --qos=student-pleiades
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=augur-gns-baseline-full-fifty-epochs-%j.log
set -uo pipefail
export PYTHONUNBUFFERED=1
W=$HOME/augur-gns-baseline-full-fifty-epochs
TAR=$HOME/augur-gns-baseline-full-fifty-epochs-code.tgz
step() { echo "$(date '+%F %T') $*"; }
mkdir -p $W
[ -s $TAR ] || { echo "MISSING $TAR"; exit 2; }
tar -xzf $TAR -C $W || exit 2
cd $W || exit 2
export PYTHONPATH=$W
for f in checkpoints/token_model_soup_b.pt results/cons_pure.pt results/cons_pure_100.pt scripts/train_gns_baseline.py scripts/eval_class_harness.py; do
  [ -s $f ] || { echo "MISSING $f"; exit 2; }
done
step "START train"
PID=
trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM
python scripts/train_gns_baseline.py --epochs 50 --resume --out checkpoints/gns_baseline.pt &
PID=$!
wait $PID || { step "FAIL train"; exit 1; }
[ -s checkpoints/gns_baseline.pt ] || { step "FAIL train: no checkpoint"; exit 1; }
step "DONE train"
step "START evaluate"
python scripts/eval_class_harness.py --stability --gns-ckpt checkpoints/gns_baseline.pt --out-dir results/class_harness &
PID=$!
wait $PID || { step "FAIL evaluate"; exit 1; }
[ -s results/class_harness/class_harness_results.json ] || { step "FAIL evaluate: no results"; exit 1; }
step "DONE evaluate"
python scripts/score_class_pass_kill.py
RC=$?
[ $RC -le 1 ] || { step "FAIL score $RC"; exit $RC; }
step "DONE score (exit $RC: 0 PASS, 1 KILL)"
step ALLDONE
