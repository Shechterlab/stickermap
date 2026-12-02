# Cluster-specific settings. Edit the paths, then check `af3_run --help` works
# on a compute node. This template assumes a Singularity/Apptainer image built
# from the AlphaFold3 repository; adapt it if your site uses modules or Docker.
AF3_SIF=/path/to/alphafold3.sif
AF3_MODELS=/path/to/af3_models        # model parameters (requested from Google DeepMind)
AF3_DB=/path/to/af3_databases         # genetic databases for the data pipeline
AF3_WORK=${AF3_WORK:-$PWD}            # directory tree holding the work directory

af3_run() {
  singularity exec --nv \
    --bind "$AF3_MODELS:/root/models,$AF3_DB:/root/public_databases,$AF3_WORK:$AF3_WORK" \
    "$AF3_SIF" python /app/alphafold/run_alphafold.py \
    --model_dir=/root/models --db_dir=/root/public_databases \
    --jax_compilation_cache_dir="$AF3_WORK/.jax_cache" "$@"
}
