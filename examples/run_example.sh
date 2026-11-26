#!/usr/bin/env bash
# End-to-end example on synthetic signals (works on any machine with Python 3).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CSV="$ROOT/examples/sample_signals.csv"
OUT="$ROOT/examples/out"
mkdir -p "$OUT"

python3 "$ROOT/scripts/peak_median_from_threshold.py" \
  --input-csv "$CSV" \
  --output-txt "$OUT/signal_B_peak_median.txt" \
  --position-col position \
  --signal-col signal_B \
  --peak-mode percentile \
  --peak-percentile 95 \
  --merge-gap-nt 50

# Read median length and round up to an integer window
W=$(python3 - <<PY
from pathlib import Path
import math
txt = Path("$OUT/signal_B_peak_median.txt").read_text()
val = [ln.split(":")[1].strip() for ln in txt.splitlines() if ln.startswith("median_peak_length_nt:")][0]
print(max(1, math.ceil(float(val))))
PY
)
echo "Using window-size=$W"

python3 "$ROOT/scripts/permutation_pv_test.py" \
  --input-csv "$CSV" \
  --output-txt "$OUT/A_vs_B.permutation.txt" \
  --position-col position \
  --fgt-col signal_A \
  --predictor-col signal_B \
  --predictor-type signal \
  --peak-mode percentile \
  --peak-percentile 95 \
  --window-size "$W" \
  --merge-gap-nt 50 \
  --n-permutations 2000 \
  --seed 7

python3 "$ROOT/scripts/plot_pv_comparison.py" \
  --input-csv "$CSV" \
  --output-png "$OUT/A_vs_B.png" \
  --position-col position \
  --target-col signal_A \
  --predictor-col signal_B \
  --target-label "signal_A" \
  --predictor-label "signal_B" \
  --peak-mode percentile \
  --peak-percentile 95 \
  --window-size "$W" \
  --merge-gap 50 \
  --perm-txt "$OUT/A_vs_B.permutation.txt" \
  --title "Example: signal_A vs signal_B"

echo "Done. See $OUT"
