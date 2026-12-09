#!/usr/bin/env bash
# Fixture run of `network` and `localize`. No network access, no AF3, no release.
# Every value in this directory is invented; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:-$(cd ../.. && pwd)}"
S="python -m stickermap -c config.yaml"

rm -rf work
mkdir -p work/uniprot
cp uniprot_seed/*.json work/uniprot/      # stands in for the UniProt download

$S fetch
echo
$S network
echo
$S localize
echo
$S calibrate
echo
echo "Outputs:"
find work \( -name '*.tsv' -o -name '*.html' \) | sort | sed 's/^/  /'
echo
echo "Open this in a browser:"
echo "  $PWD/work/network/network.html"
