# Albert Einstein College of Medicine HPC — AlphaFold3 via the `alphafold3` module.
#
# The site module loads Singularity and exports AF3_IMAGE, AF3_MODELS and
# AF3_DATABASES (pointing at /public/apps/alphafold3/). Point config.yaml at
# this file:  slurm: {env: slurm/env_einstein.sh}
#
# Before a real run, on a compute node, check:  source this file; af3_run --help
#
# Open access items (TDX ticket 30131894) this file works around:
#   * model weights /public/apps/alphafold3/models/af3.bin are root-only. The AF3
#     README now links a direct download (no request form):
#       https://storage.googleapis.com/alphafold3/af3.bin.zst
#     under Google's weights terms (non-commercial use; an individual copy may not
#     be shared with anyone else). Download your own copy into a private directory,
#     run `zstd -d af3.bin.zst`, then:  export AF3_MODEL_DIR=/path/to/that/dir
#   * databases/mmcif_files must be o+rx for the data pipeline (templates); if it
#     is not yet, the msa step fails on templates — ask IT, or run with
#     --norun_templates by setting AF3_MSA_FLAGS below.

module load alphafold3/alphafold3 2>/dev/null || true

# The module exports these; fail loudly if it did not load.
AF3_SIF="${AF3_IMAGE:?AF3_IMAGE not set — did 'module load alphafold3/alphafold3' run?}"
AF3_MODELS="${AF3_MODEL_DIR:-${AF3_MODELS:?AF3_MODELS not set by the module}}"
AF3_DB="${AF3_DATABASES:?AF3_DATABASES not set by the module}"
AF3_WORK="${AF3_WORK:-$PWD}"          # tree holding the stickermap work directory
AF3_NV="${AF3_NV:---nv}"              # GPU passthrough; set AF3_NV="" for CPU-only data-pipeline nodes
AF3_MSA_FLAGS="${AF3_MSA_FLAGS:-}"    # e.g. --norun_templates if mmcif_files is unreadable
AF3_TMP="${AF3_TMP:-$AF3_WORK/.jax_cache}"

af3_run() {
  mkdir -p "$AF3_TMP"
  singularity exec $AF3_NV \
    --bind "$AF3_MODELS:/root/models,$AF3_DB:/root/public_databases,$AF3_WORK:$AF3_WORK,$AF3_TMP:$AF3_TMP" \
    "$AF3_SIF" python /app/alphafold/run_alphafold.py \
    --model_dir=/root/models --db_dir=/root/public_databases \
    --jax_compilation_cache_dir="$AF3_TMP" \
    $AF3_MSA_FLAGS "$@"
}
