#!/bin/sh
# Usage: scripts/fpga/sync_board.sh [host]   (run from anywhere)
# Board has no rsync -> tar over ssh (copies everything, no delta).
cd "$(dirname "$0")/../.."
H=${1:-caps-fpga}
D=/root/SAR_DDC

tar cf - inference_cpp models scripts/fpga/stream_decode.sh scripts/fpga/stream_norm_compare.sh | ssh $H "mkdir -p $D && tar xf - -C $D"

# Data: stream tile (256 MB) -- only copied when missing/different size on the board.
T=data/stream_tile_1k_i16.npy
L=$(wc -c < "$T")
R=$(ssh $H "mkdir -p $D/data && wc -c < $D/$T 2>/dev/null || echo 0")
if [ "$L" != "$R" ]; then
    echo "copying $T ($L bytes)"
    tar cf - "$T" | ssh $H "tar xf - -C $D"
else
    echo "$T up to date on board"
fi

T=data/stream_tile_big_i16.npy
L=$(wc -c < "$T")
R=$(ssh $H "mkdir -p $D/data && wc -c < $D/$T 2>/dev/null || echo 0")
if [ "$L" != "$R" ]; then
    echo "copying $T ($L bytes)"
    tar cf - "$T" | ssh $H "tar xf - -C $D"
else
    echo "$T up to date on board"
fi