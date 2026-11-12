#!/bin/sh
# Host-side: (optionally run the board comparison,) fetch norm_compare/ and score it.
#   scripts/fpga/score_norm_compare.sh [--run] [host]
#     --run   first run stream_norm_compare.sh on the board (encode + decode linear/neon/hw);
#             needs lognorm_setup_exp.sh done and `sync_board.sh` pushed.
#   host      board ssh alias (default caps-fpga)
# Needs the DDC_FPGA conda env (numpy, rootutils).
# Output: a fresh results/norm_compare/<YYYYmmdd_HHMMSS>/ holding the fetched .ddc, _recon.npy,
# encode logs and scores.json (earlier runs are never overwritten).
set -e
cd "$(dirname "$0")/../.."

RUN=0
[ "${1:-}" = "--run" ] && { RUN=1; shift; }
H=${1:-caps-fpga}
D=/home/amd-edf/SAR_DDC

[ "$RUN" = 1 ] && ssh "$H" "sh $D/scripts/fpga/stream_norm_compare.sh"

OUT=results/norm_compare/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
# Board has no rsync -> tar over ssh. Fetch .ddc + _recon.npy (scored) and the encode logs (timings).
ssh "$H" "cd $D/norm_compare && tar cf - *.ddc *_recon.npy *_encode.log" | tar xf - -C "$OUT"

python scripts/evaluation/score_norm_compare.py --dir "$OUT" --out "$OUT/scores.json"
echo "Saved: $OUT"
