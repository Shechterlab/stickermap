#!/bin/bash
# Optional: fetch your own copy of AlphaFold3 weights.
#   --variant af3     af3.bin               (default; standard AF3)
#   --variant af3_la  af3_leaving_atom.bin  (AF3 Leaving Atom, for --model af3_la)
# Not needed where a site already provides them (e.g. site/einstein.sh uses the
# shared copy under /public/apps/alphafold3). Use this only if that copy is
# unreadable to you, or on a machine without one.
#
# The weights are under Google DeepMind's AlphaFold 3 Model Parameters Terms of
# Use (non-commercial). Read them first:
#   https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
# The download links are the ones in the AlphaFold3 README (both variants use the
# same terms): https://github.com/google-deepmind/alphafold3#obtaining-model-parameters
# AF3 loads the single model file in a directory, so give each variant its own DEST.
#
#   tools/fetch_weights.sh DEST [--variant af3|af3_la] [--mode 600] [--keep-zst]
#   AF3_WEIGHTS_URL=... tools/fetch_weights.sh DEST     # override the source (mirror, local copy)
set -euo pipefail
usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
DEST=""; MODE=600; KEEP=0; VARIANT=af3
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --keep-zst) KEEP=1; shift ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) DEST=$1; shift ;;
  esac
done
[ -n "$DEST" ] || usage 2
case "$VARIANT" in
  af3)    NAME=af3.bin; VAR=AF3_MODELS; EIN=AF3_MODEL_DIR ;;
  af3_la) NAME=af3_leaving_atom.bin; VAR=AF3_MODELS_LA; EIN=AF3_MODEL_DIR_LA ;;
  *) echo "fetch_weights: --variant must be af3 or af3_la" >&2; exit 2 ;;
esac
URL="${AF3_WEIGHTS_URL:-https://storage.googleapis.com/alphafold3/$NAME.zst}"
command -v zstd >/dev/null || { echo "fetch_weights: zstd not found (module load zstd, or install it)" >&2; exit 1; }
mkdir -p "$DEST"; chmod 700 "$DEST"
other=$(ls "$DEST" 2>/dev/null | grep -E '\.bin(\.zst)?$' | grep -vxE "$NAME(\.zst)?" || true)
if [ -n "$other" ]; then
  echo "fetch_weights: $DEST already holds another model ($other); AF3 needs one per directory" >&2; exit 1
fi
if [ -s "$DEST/$NAME" ]; then
  echo "fetch_weights: $DEST/$NAME already exists; nothing to do"
else
  zst="$DEST/$NAME.zst"
  if [ -f "$URL" ]; then cp "$URL" "$zst"                         # a local file
  elif command -v curl >/dev/null; then curl -fL --retry 3 -o "$zst.part" "$URL" && mv "$zst.part" "$zst"
  else wget -O "$zst.part" "$URL" && mv "$zst.part" "$zst"; fi
  zstd -tq "$zst"                                                 # integrity check
  zstd -dq "$zst" -o "$DEST/$NAME"
  [ "$KEEP" = 1 ] || rm -f "$zst"
fi
chmod "$MODE" "$DEST/$NAME"
echo "fetch_weights: $DEST/$NAME ($(du -h "$DEST/$NAME" | cut -f1), mode $MODE)"
echo "Point the site file at it, e.g. before running stickermap:"
echo "  export $EIN=$(cd "$DEST" && pwd)   # site/einstein.sh"
echo "  export $VAR=$(cd "$DEST" && pwd)   # site/generic.sh and others"
