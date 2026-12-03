#!/bin/bash
# End-to-end smoke test of AF3 on the cluster: container + GPU + weights only.
# MSA-free inputs, so no genetic databases or mmcif_files are needed.
#   sbatch benchmarks/smoke/run_smoke.sbatch            (from the repo root)
# Set the partition/gres lines for your cluster (Einstein: ask IT for the GPU partition name).
#SBATCH --job-name=af3_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=benchmarks/smoke/smoke_%j.out
set -euo pipefail
ENV=${AF3_ENV:-slurm/env_einstein.sh}
export AF3_WORK=$PWD
python -m stickermap -c config.yaml preflight      # fails in seconds if the env is wrong
source "$ENV"
nvidia-smi -L
af3_run --input_dir=benchmarks/smoke/inputs --output_dir=benchmarks/smoke/outputs \
  --norun_data_pipeline --force_output_dir
for j in smoke_smn1tudor_smd3tail_unmod smoke_smn1tudor_smd3tail_sdma; do
  f=benchmarks/smoke/outputs/$j/${j}_summary_confidences.json
  [ -s "$f" ] && echo "$j: $(python -c "import json;d=json.load(open('$f'));print('ranking',d['ranking_score'],'iptm',d.get('iptm'),'chain_pair_iptm',d['chain_pair_iptm'][0][1])")" \
             || { echo "$j: MISSING $f"; exit 1; }
done
echo "smoke test passed"
