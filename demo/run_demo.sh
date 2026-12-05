#!/bin/bash
# End-to-end dry run of stages 0-3 with the mock predictor (no GPU, no AF3).
# Needs network access to rest.uniprot.org for the fetch step.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=..
S="python3 -m stickermap -c config.yaml"
$S fetch
$S msa;                 ../tools/run_local.sh work msa
$S pairs
$S assemble --stage 1;  ../tools/run_local.sh work stage1
$S score --stage 1
$S tiles
$S assemble --stage 2;  ../tools/run_local.sh work stage2
$S score --stage 2
$S sets
$S assemble --stage 3;  ../tools/run_local.sh work stage3
$S score --stage 3
$S bench-prepare --file benchmark.tsv;  ../tools/run_local.sh work benchmark
$S bench-score          # add --apply to use calibrated thresholds (needs a real benchmark)
$S submit --step s1     # prints the submission (site: mock = local; site: einstein = sbatch)
$S controls --isomeric   # token-matched SDMA/ADMA control entities (if any methylarginine sites)
$S report                # work/REPORT.md: claim levels, empirical FDR, controls checklist
$S figures               # work/figures/report.html: interactive dashboard + per-figure SVGs
$S hypotheses            # work/hypotheses.tsv: each PTM-dependent hit as a testable claim
