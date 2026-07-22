#!/usr/bin/env bash
# Sec. 5.3 (Tables 6-7 / Fig. 2): Tree-BSGS (H(0)) vs Tree-BSGS + partial relin
# vs Stream-BSGS vs Stream-BSGS (b-halved). Same parameters as run_end_to_end.sh.
set -euo pipefail
BIN=${BIN:-build}
OUT=${OUT:-results/ablation}
REPS=${REPS:-1}
mkdir -p "$OUT"
for rep in $(seq 1 "$REPS"); do
  for D in 14 15 16; do
    for S in bfv bgv ckks; do
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_treebsgs_d${D}_r${rep}.txt" \
        "$BIN/tree_bsgs_${S}" --logDeg "$D" --depth 17 --csv "$OUT/tree_${S}.csv"
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_treePR_d${D}_r${rep}.txt" \
        "$BIN/stream_bsgs_${S}" --logDeg "$D" --depth 17 --mode original --csv "$OUT/stream_${S}.csv"
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_stream_d${D}_r${rep}.txt" \
        "$BIN/stream_bsgs_${S}" --logDeg "$D" --depth 17 --mode streaming --csv "$OUT/stream_${S}.csv"
      STREAM_BSGS_RSS_LOG="$OUT/rss_${S}_bhalf_d${D}_r${rep}.txt" \
        "$BIN/stream_bsgs_${S}" --logDeg "$D" --depth 17 --mode streaming --bHalved --csv "$OUT/stream_${S}.csv"
    done
  done
done