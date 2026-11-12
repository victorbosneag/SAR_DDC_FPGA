#!/bin/sh
# Decode a stream_pipeline .ddc back to per-patch reconstructions. Runs ON THE BOARD
# (g_s on the DPU), e.g. after `scp scripts/fpga/stream_decode.sh caps-fpga:/home/root/SAR_DDC/`.
#
#   ./stream_decode.sh <in.ddc> [out.npy] [extra stream_pipeline flags...]
#       out.npy default: <in>_recon.npy next to the input
#       extra flags are passed through (e.g. --neon, --verbose)
#
#   SAR_DDC_ROOT  board project root       (default /home/root/SAR_DDC)
#   MODEL_DIR     model used to decode     (default $SAR_DDC_ROOT/active_model); must be the
#                 model the .ddc was encoded with — stream_pipeline checks the arch, not the weights
#
# Output: float32 .npy, shape (n_patches, 256, 256), linear amplitude. A full 8192x8192 tile
# (1089 patches) is ~272 MiB. Stitch into a scene on the host:
#   python scripts/evaluation/stitch_ddc.py --ddc <in.ddc> --patches <out.npy> --out <scene.npy>
set -e

die() { echo "stream_decode: $*" >&2; exit 1; }

ROOT=${SAR_DDC_ROOT:-/home/root/SAR_DDC}
MODEL_DIR=${MODEL_DIR:-$ROOT/active_model}
BIN=$ROOT/build_cpp/stream_pipeline

[ $# -ge 1 ] || die "usage: $0 <in.ddc> [out.npy] [extra stream_pipeline flags...]"
IN=$1; shift
case ${1:-} in
    ""|-*) OUT=${IN%.ddc}_recon.npy ;;
    *)     OUT=$1; shift ;;
esac

[ -f "$IN" ]  || die "no such .ddc: $IN"
[ -x "$BIN" ] || die "no stream_pipeline binary at $BIN (build it in $ROOT/build_cpp)"
[ -d "$MODEL_DIR/entropy_params" ] || die "no entropy_params in $MODEL_DIR"
for a in "$@"; do
    # stream_decode_ddc sets the normalization without a LogNorm instance -> it would throw later
    [ "$a" = "--hw-norm" ] && die "--hw-norm is not supported for decode (compress only)"
done

n=0
for x in "$MODEL_DIR"/*.xmodel; do [ -f "$x" ] && { XMODEL=$x; n=$((n + 1)); }; done
[ "$n" -eq 1 ] || die "expected exactly one .xmodel in $MODEL_DIR, found $n"

echo "decode $IN -> $OUT (model $MODEL_DIR)" >&2
exec "$BIN" --xmodel "$XMODEL" --params "$MODEL_DIR/entropy_params" --decode "$IN" --out "$OUT" "$@"
