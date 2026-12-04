# A single GPU machine (workstation or cloud VM) running AF3 from Docker.
AF3_RUNTIME=docker
AF3_DOCKER_IMAGE="${AF3_DOCKER_IMAGE:-alphafold3}"   # tag built from the AF3 repository
AF3_MODELS="${AF3_MODELS:-$HOME/af3/models}"
AF3_DB="${AF3_DB:-$HOME/af3/public_databases}"
AF3_MODELS_LA="${AF3_MODELS_LA:-$HOME/af3/models_la}"   # af3_leaving_atom.bin, for --model af3_la
source "$(dirname "${BASH_SOURCE[0]}")/af3_run.sh"
