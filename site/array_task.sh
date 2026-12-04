#!/bin/bash
# One array task = one directory of AF3 input JSONs. Scheduler-agnostic: the task
# index comes from whichever scheduler started the job (0-based internally).
#   array_task.sh TASKS MODE OUTDIR [MODEL]   (or STICKERMAP_TASKS/_MODE/_OUTDIR/_MODEL)
#   MODE: msa   -> data pipeline only (CPU)
#         infer -> inference only (GPU); inputs already carry MSAs and templates
#   MODEL: af3 (default) | af3_la: which weights af3_run uses (exported as AF3_VARIANT)
# AF3_ENV must name a site file (site/<name>.sh) that defines af3_run.
set -euo pipefail
TASKS=${1:-${STICKERMAP_TASKS:?}}; MODE=${2:-${STICKERMAP_MODE:?}}; OUTDIR=${3:-${STICKERMAP_OUTDIR:?}}
export AF3_VARIANT=${4:-${STICKERMAP_MODEL:-${AF3_VARIANT:-af3}}}
if   [ -n "${STICKERMAP_TASK_ID:-}" ];   then IDX=$STICKERMAP_TASK_ID
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ];  then IDX=$SLURM_ARRAY_TASK_ID     # submitted as 0..N-1
elif [ -n "${PBS_ARRAY_INDEX:-}" ];      then IDX=$PBS_ARRAY_INDEX         # submitted as 0..N-1
elif [ -n "${LSB_JOBINDEX:-}" ];         then IDX=$((LSB_JOBINDEX - 1))    # LSF arrays start at 1
elif [ -n "${SGE_TASK_ID:-}" ];          then IDX=$((SGE_TASK_ID - 1))     # SGE arrays start at 1
else echo "array_task: no task index (not started by a scheduler array?)" >&2; exit 1; fi
INPUT_DIR=$(sed -n "$((IDX + 1))p" "$TASKS")
[ -n "$INPUT_DIR" ] || { echo "No task for index $IDX" >&2; exit 1; }
[ "$MODE" = msa ] && export AF3_GPU=0   # data pipeline is CPU-only
# mount the work directory (OUTDIR is <workdir>/<step>/outputs) unless the site file chose
export AF3_WORK="${AF3_WORK:-$(cd "$(dirname "$OUTDIR")/.." 2>/dev/null && pwd || dirname "$(dirname "$OUTDIR")")}"
source "${AF3_ENV:?AF3_ENV must name a site file}"
mkdir -p "$OUTDIR"
echo "[$(date)] $MODE task $IDX ($AF3_VARIANT): $INPUT_DIR -> $OUTDIR"
if [ "$MODE" = msa ]; then
  af3_run --input_dir="$INPUT_DIR" --output_dir="$OUTDIR" --norun_inference --force_output_dir
else
  af3_run --input_dir="$INPUT_DIR" --output_dir="$OUTDIR" --norun_data_pipeline --force_output_dir
fi
echo "[$(date)] done"
