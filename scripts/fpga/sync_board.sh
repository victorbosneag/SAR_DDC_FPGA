#!/bin/sh
# Usage: scripts/fpga/sync_board.sh [host]   (run from anywhere)
set -eu
SSH_CONFIG=$(cd "$(dirname "$0")/.." && pwd)/ssh-config/config  # next to fpga/
cd "$(dirname "$0")/../.."
H=${1:-caps-fpga}
D=/root/SAR_DDC

ssh -F "$SSH_CONFIG" "$H" "mkdir -p $D"
rsync -avR --progress --partial -e "ssh -F $SSH_CONFIG" \
    inference_cpp models data \
    scripts/fpga/stream_decode.sh scripts/fpga/stream_norm_compare.sh \
    "$H:$D/"
