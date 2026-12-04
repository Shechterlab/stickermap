# Generic site: AF3 in a Singularity/Apptainer image. Edit the defaults or export
# the variables before running; see site/af3_run.sh for every option.
AF3_RUNTIME="${AF3_RUNTIME:-singularity}"            # or apptainer
AF3_SIF="${AF3_SIF:-/path/to/alphafold3.sif}"
AF3_MODELS="${AF3_MODELS:-/path/to/af3_models}"      # holds af3.bin (tools/fetch_weights.sh)
AF3_DB="${AF3_DB:-/path/to/af3_databases}"
AF3_MODELS_LA="${AF3_MODELS_LA:-}"                    # optional: af3_leaving_atom.bin, for --model af3_la
source "$(dirname "${BASH_SOURCE[0]}")/af3_run.sh"
