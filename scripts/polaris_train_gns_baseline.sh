#!/bin/bash
#SBATCH --job-name=augur-gns-style-message-passing-baseline-3-layers
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --qos=student-pleiades
#SBATCH --time=01:15:00
#SBATCH --requeue
#SBATCH --nice=0
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=augur-gns-style-message-passing-baseline-3-layers-%j.log
# Pre-registration: docs/debugging/experiment-log.md 2026-11-14 gns-style-message-passing-baseline-3-layers.
# EPOCHS is cut from 50 to 30 to fit the 1 GPU-hour class-project budget (unroll switches at epochs 6 and 18, lr drop at 24).
# Requeue-safe: full state is saved every epoch and on SIGTERM; sbatch this script again to resume.
set -uo pipefail
export PYTHONUNBUFFERED=1
EPOCHS=30
W=$HOME/augur-gns-style-message-passing-baseline-3-layers
TAR=$HOME/augur-gns-style-message-passing-baseline-3-layers-code.tgz
mkdir -p $W
[ -s $TAR ] || { echo "MISSING $TAR"; exit 2; }
tar -xzf $TAR -C $W || exit 2
cd $W || exit 2
export PYTHONPATH=$W
for f in model/gns_baseline.py scripts/train_gns_baseline.py scripts/train_conservative.py scripts/energy_probe2.py tests/test_gns_baseline.py; do
  [ -e $f ] || { echo "MISSING $f"; exit 2; }
done
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p checkpoints
T0=$(date +%s)
python -m pytest tests/test_gns_baseline.py -q || { echo "CPU TEST STAGE FAILED"; exit 3; }
PID=
trap 'kill -TERM $PID 2>/dev/null; wait $PID; exit 143' TERM
python scripts/train_gns_baseline.py --epochs $EPOCHS --resume --out checkpoints/gns_baseline.pt &
PID=$!
wait $PID
RC=$?
[ $RC -eq 0 ] || { echo "train exit $RC"; exit $RC; }
[ -s checkpoints/gns_baseline.pt ] || { echo "MISSING OUTPUT checkpoints/gns_baseline.pt"; exit 1; }
echo "TOTAL_SECONDS $(( $(date +%s) - T0 ))"
echo ALLDONE
