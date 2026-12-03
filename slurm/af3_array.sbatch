#!/bin/bash
# One Slurm array task = one directory of AF3 input JSONs.
# Usage (normally via `python -m stickermap submit`):
#   sbatch --array=0-N ... --export=ALL,AF3_ENV=/path/env.sh af3_array.sbatch TASKS MODE OUTDIR
#   MODE: msa   -> data pipeline only (CPU)
#         infer -> inference only (GPU); inputs already carry MSAs and templates
set -euo pipefail
TASKS=$1; MODE=$2; OUTDIR=$3
INPUT_DIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
[ -n "$INPUT_DIR" ] || { echo "No task for index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
[ "$MODE" = msa ] && export AF3_NV=""   # data pipeline is CPU-only; skip GPU passthrough
source "$AF3_ENV"   # defines the af3_run function for this cluster
mkdir -p "$OUTDIR"
echo "[$(date)] $MODE $INPUT_DIR -> $OUTDIR"
if [ "$MODE" = msa ]; then
  af3_run --input_dir="$INPUT_DIR" --output_dir="$OUTDIR" --norun_inference --force_output_dir
else
  af3_run --input_dir="$INPUT_DIR" --output_dir="$OUTDIR" --norun_data_pipeline --force_output_dir
fi
echo "[$(date)] done"
