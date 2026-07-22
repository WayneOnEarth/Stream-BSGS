#!/usr/bin/env bash
# Sec. 5.2 (Table 5 / Fig. 1): PS vs Stream-BSGS vs Stream-BSGS (b-halved).
# N=32768, depth=17, t=65537 (BFV/BGV), CKKS logDelta=50 / first 60 (binary defaults).
# The paper averages 5 independent runs; set REPS=5 to match.
set -euo pipefail
BIN=${BIN:-build}
OUT=${OUT:-results/end_to_end}
REPS=${REPS:-1}
mkdir -p "$OUT"
for rep in $(seq 1 "$REPS"); do
  for D in 14 15 16; do
    for S in bfv bgv ckks; do
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_ps_d${D}_r${rep}.txt" \
        "$BIN/ps_${S}" --logDeg "$D" --depth 17 --csv "$OUT/ps_${S}.csv"
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_stream_d${D}_r${rep}.txt" \
        "$BIN/stream_bsgs_${S}" --logDeg "$D" --depth 17 --mode streaming --csv "$OUT/stream_${S}.csv"
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_bhalf_d${D}_r${rep}.txt" \
        "$BIN/stream_bsgs_${S}" --logDeg "$D" --depth 17 --mode streaming --bHalved --csv "$OUT/stream_${S}.csv"
    done
  done
done