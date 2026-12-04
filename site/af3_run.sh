# Shared AlphaFold3 launcher. Site files set the variables below, then source this.
# It defines one function, af3_run, that passes its arguments to run_alphafold.py.
#
#   AF3_RUNTIME     singularity (default) | apptainer | docker | native
#   AF3_SIF         container image (singularity, apptainer)
#   AF3_DOCKER_IMAGE  image name (docker)
#   AF3_ENTRY       command that starts AF3. Default inside a container:
#                   "python /app/alphafold/run_alphafold.py". Required for native,
#                   e.g. "python /opt/alphafold3/run_alphafold.py".
#   AF3_MODELS      directory holding af3.bin
#   AF3_MODELS_LA   directory holding af3_leaving_atom.bin (AF3 Leaving Atom weights);
#                   only needed for --model af3_la. Must not also hold af3.bin.
#   AF3_VARIANT     af3 (default) | af3_la; set per task by site/array_task.sh
#   AF3_LA_FLAGS    extra flags for af3_la (default --fix_standalone_glycans=true,
#                   which the AF3 README recommends with these weights)
#   AF3_DB          genetic databases (the data pipeline needs these, inference does not)
#   AF3_WORK        directory tree holding the stickermap work directory (default: $PWD)
#   AF3_GPU         1 (default) passes the GPU into the container; the task runner
#                   sets 0 for the CPU-only data-pipeline step
#   AF3_MSA_FLAGS   extra run_alphafold.py flags, e.g. --norun_templates
#   AF3_BIND_EXTRA  extra mounts "src:dst,src:dst" (singularity/apptainer/docker)
#   AF3_TMP         JAX compilation cache (default: $AF3_WORK/.jax_cache)

AF3_RUNTIME="${AF3_RUNTIME:-singularity}"
AF3_WORK="${AF3_WORK:-$PWD}"
AF3_GPU="${AF3_GPU:-1}"
AF3_MSA_FLAGS="${AF3_MSA_FLAGS:-}"
AF3_TMP="${AF3_TMP:-$AF3_WORK/.jax_cache}"

af3_run() {
  mkdir -p "$AF3_TMP"
  local entry="${AF3_ENTRY:-python /app/alphafold/run_alphafold.py}"
  local models="$AF3_MODELS" vflags=""
  case "${AF3_VARIANT:-af3}" in
    af3) ;;
    af3_la)
      [ -n "${AF3_MODELS_LA:-}" ] || { echo "af3_run: --model af3_la needs AF3_MODELS_LA (directory holding af3_leaving_atom.bin)" >&2; return 2; }
      models="$AF3_MODELS_LA"; vflags="${AF3_LA_FLAGS---fix_standalone_glycans=true}" ;;
    *) echo "af3_run: unknown AF3_VARIANT '$AF3_VARIANT'" >&2; return 2 ;;
  esac
  case "$AF3_RUNTIME" in
    singularity|apptainer)
      local gpu=""; [ "$AF3_GPU" = 1 ] && gpu="--nv"
      local binds="$models:/root/models,$AF3_DB:/root/public_databases,$AF3_WORK:$AF3_WORK,$AF3_TMP:$AF3_TMP"
      [ -n "${AF3_BIND_EXTRA:-}" ] && binds="$binds,$AF3_BIND_EXTRA"
      # shellcheck disable=SC2086
      "$AF3_RUNTIME" exec $gpu --bind "$binds" "$AF3_SIF" $entry \
        --model_dir=/root/models --db_dir=/root/public_databases \
        --jax_compilation_cache_dir="$AF3_TMP" $vflags $AF3_MSA_FLAGS "$@" ;;
    docker)
      local gpu=(); [ "$AF3_GPU" = 1 ] && gpu=(--gpus all)
      local vols=(-v "$models:/root/models" -v "$AF3_DB:/root/public_databases"
                  -v "$AF3_WORK:$AF3_WORK" -v "$AF3_TMP:$AF3_TMP")
      local b; IFS=',' read -ra extra <<< "${AF3_BIND_EXTRA:-}"
      for b in "${extra[@]}"; do [ -n "$b" ] && vols+=(-v "$b"); done
      # shellcheck disable=SC2086
      docker run --rm "${gpu[@]}" "${vols[@]}" -w "$AF3_WORK" "$AF3_DOCKER_IMAGE" $entry \
        --model_dir=/root/models --db_dir=/root/public_databases \
        --jax_compilation_cache_dir="$AF3_TMP" $vflags $AF3_MSA_FLAGS "$@" ;;
    native)
      [ -n "${AF3_ENTRY:-}" ] || { echo "af3_run: set AF3_ENTRY for AF3_RUNTIME=native" >&2; return 2; }
      # shellcheck disable=SC2086
      $AF3_ENTRY --model_dir="$models" --db_dir="$AF3_DB" \
        --jax_compilation_cache_dir="$AF3_TMP" $vflags $AF3_MSA_FLAGS "$@" ;;
    *) echo "af3_run: unknown AF3_RUNTIME '$AF3_RUNTIME'" >&2; return 2 ;;
  esac
}
