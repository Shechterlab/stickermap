#!/bin/bash
# Run every task of a step in sequence, without Slurm, through the same array
# script the cluster uses. For dry runs with slurm/env_mock.sh.
#   tools/run_local.sh WORKDIR STEP     (STEP: msa | stage1 | stage2 | stage3)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$1; STEP=$2
export STICKERMAP_ROOT=$ROOT AF3_ENV=${AF3_ENV:-$ROOT/slurm/env_mock.sh}
MODE=infer; [ "$STEP" = msa ] && MODE=msa
N=$(grep -c . "$WORK/$STEP/tasks.txt" || true)
for ((i = 0; i < N; i++)); do
  SLURM_ARRAY_TASK_ID=$i bash "$ROOT/slurm/af3_array.sbatch" \
    "$WORK/$STEP/tasks.txt" "$MODE" "$WORK/$STEP/outputs" > /dev/null
done
echo "$STEP: ran $N task(s)"
