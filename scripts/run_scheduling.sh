#!/usr/bin/env bash
# Sec. 5.1 (Tables 3-4): CKKS Chebyshev tree-combination scheduling validation.
# Binary defaults: N=65536, depth=20, scaling 59 bits, first 60 bits.
set -euo pipefail
BIN=${BIN:-build}
OUT=${OUT:-results/scheduling}
mkdir -p "$OUT"

# Table 3: H(0)/H(1)/H(2) under r=1, plus H(2) under full relin (r=2), s = 16..1024
for logS in 4 5 6 7 8 9 10; do
  for k in 0 1 2; do
    "$BIN/chebyshev_scheduling_partial" --logS "$logS" --switchLevel "$k" --csv "$OUT/partial.csv"
  done
  "$BIN/chebyshev_scheduling_full" --logS "$logS" --switchLevel 2 --csv "$OUT/full.csv"
done

# Table 4: time vs. precision at s=256, H(0)..H(4), r=1
for k in 0 1 2 3 4; do
  "$BIN/chebyshev_scheduling_partial" --logS 8 --switchLevel "$k" --csv "$OUT/precision.csv"
done