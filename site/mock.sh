# Mock predictor: no GPU, no AF3. Scores are pseudo-random and mean nothing.
AF3_RUNTIME=mock
_SM_MOCK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/tools/mock_af3.py"
af3_run() { python3 "$_SM_MOCK" --mock_variant="${AF3_VARIANT:-af3}" "$@"; }
