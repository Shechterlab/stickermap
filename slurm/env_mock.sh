# Stand-in for env.sh that calls the mock predictor (no GPU, no AF3 install).
# Scores from the mock are pseudo-random and have no biological meaning.
af3_run() { python3 "$STICKERMAP_ROOT/tools/mock_af3.py" "$@"; }
