# Albert Einstein College of Medicine HPC. The `alphafold3` module loads
# Singularity and exports AF3_IMAGE, AF3_MODELS and AF3_DATABASES, all under
# /public/apps/alphafold3/ (shared image, weights and databases).
module load alphafold3/alphafold3 2>/dev/null || true
AF3_RUNTIME=singularity
AF3_SIF="${AF3_IMAGE:?AF3_IMAGE not set: did 'module load alphafold3/alphafold3' run?}"
# Shared /public weights by default. AF3_MODEL_DIR points at another copy if needed.
AF3_MODELS="${AF3_MODEL_DIR:-${AF3_MODELS:?AF3_MODELS not set by the module}}"
AF3_DB="${AF3_DATABASES:?AF3_DATABASES not set by the module}"
source "$(dirname "${BASH_SOURCE[0]}")/af3_run.sh"
