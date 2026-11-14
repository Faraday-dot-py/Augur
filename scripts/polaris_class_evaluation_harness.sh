#!/bin/bash
#SBATCH --job-name=augur-class-evaluation-harness
#SBATCH --partition=gpu
#SBATCH --qos=student-pleiades
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=augur-class-evaluation-harness-%j.log

set -euo pipefail
export PYTHONUNBUFFERED=1
mkdir -p "$HOME/augur-class-evaluation-harness"
cd "$HOME/augur-class-evaluation-harness"
tar -xzf "$HOME/class_harness_code.tgz"
export PYTHONPATH=.
for f in checkpoints/token_model_soup_b.pt results/cons_pure.pt results/cons_pure_100.pt scripts/eval_class_harness.py; do test -s "$f"; done
GNS_ARGS=()
if [ -s "$HOME/gns_style.pt" ]; then GNS_ARGS=(--gns-ckpt "$HOME/gns_style.pt"); fi
python scripts/eval_class_harness.py --stability "${GNS_ARGS[@]}" --out-dir results/class_harness
python scripts/score_class_pass_kill.py || echo "scorer exit $?"
echo ALLDONE
