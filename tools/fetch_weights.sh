#!/bin/bash
# Optional: fetch your own copy of the AlphaFold3 weights (af3.bin).
# Not needed where a site already provides them (e.g. site/einstein.sh uses the
# shared copy under /public/apps/alphafold3). Use this only if that copy is
# unreadable to you, or on a machine without one.
#
# The weights are under Google DeepMind's AlphaFold 3 Model Parameters Terms of
# Use (non-commercial). Read them first:
#   https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
# The download link is the one in the AlphaFold3 README:
#   https://github.com/google-deepmind/alphafold3#obtaining-model-parameters
#
#   tools/fetch_weights.sh DEST [--mode 600] [--keep-zst]
#   AF3_WEIGHTS_URL=... tools/fetch_weights.sh DEST     # override the source (mirror, local copy)
set -euo pipefail
usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
DEST=""; MODE=600; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=$2; shift 2 ;;
    --keep-zst) KEEP=1; shift ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) DEST=$1; shift ;;
  esac
done
[ -n "$DEST" ] || usage 2
URL="${AF3_WEIGHTS_URL:-https://storage.googleapis.com/alphafold3/af3.bin.zst}"
command -v zstd >/dev/null || { echo "fetch_weights: zstd not found (module load zstd, or install it)" >&2; exit 1; }
mkdir -p "$DEST"; chmod 700 "$DEST"
if [ -s "$DEST/af3.bin" ]; then
  echo "fetch_weights: $DEST/af3.bin already exists; nothing to do"
else
  zst="$DEST/af3.bin.zst"
  if [ -f "$URL" ]; then cp "$URL" "$zst"                         # a local file
  elif command -v curl >/dev/null; then curl -fL --retry 3 -o "$zst.part" "$URL" && mv "$zst.part" "$zst"
  else wget -O "$zst.part" "$URL" && mv "$zst.part" "$zst"; fi
  zstd -tq "$zst"                                                 # integrity check
  zstd -dq "$zst" -o "$DEST/af3.bin"
  [ "$KEEP" = 1 ] || rm -f "$zst"
fi
chmod "$MODE" "$DEST/af3.bin"
echo "fetch_weights: $DEST/af3.bin ($(du -h "$DEST/af3.bin" | cut -f1), mode $MODE)"
echo "Point the site file at it, e.g. before running stickermap:"
echo "  export AF3_MODEL_DIR=$(cd "$DEST" && pwd)   # site/einstein.sh"
echo "  export AF3_MODELS=$(cd "$DEST" && pwd)      # site/generic.sh and others"
