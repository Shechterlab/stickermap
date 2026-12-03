#!/bin/bash
# Run every task of a step in sequence on this machine, through the same task
# script the clusters use. Default site file: site/mock.sh (dry runs).
#   tools/run_local.sh WORKDIR STEP     (STEP: msa | stage1 | stage2 | stage3 | benchmark | smoke)
#   AF3_ENV=site/workstation_docker.sh tools/run_local.sh work stage1   # a real local GPU
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$1; STEP=$2
export AF3_ENV=${AF3_ENV:-$ROOT/site/mock.sh}
MODE=infer; [ "$STEP" = msa ] && MODE=msa
N=$(grep -c . "$WORK/$STEP/tasks.txt" || true)
for ((i = 0; i < N; i++)); do
  STICKERMAP_TASK_ID=$i bash "$ROOT/site/array_task.sh" \
    "$WORK/$STEP/tasks.txt" "$MODE" "$WORK/$STEP/outputs" > /dev/null
done
echo "$STEP: ran $N task(s)"
