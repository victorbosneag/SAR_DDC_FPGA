#!/bin/sh
# Compress the tile with linear, NEON and hardware normalization, then decode each .ddc.
# Runs on the board, after lognorm_setup_exp.sh (needed for --hw-norm).
# Outputs in /home/root/SAR_DDC/norm_compare/: <method>.ddc, <method>_recon.npy, <method>_encode.log.
# Decode has no hardware path, so hw.ddc is decoded with linear denormalization.
set -e
cd /home/amd-edf/SAR_DDC
M=active_model
OUT=norm_compare
mkdir -p $OUT

ENC="build_cpp/stream_pipeline --xmodel $M/*.xmodel --params $M/entropy_params --manifest $M/manifest.json --tile data/stream_tile_1k_i16.npy"
DEC="build_cpp/stream_pipeline --xmodel $M/*.xmodel --params $M/entropy_params"

$ENC --out $OUT/linear.ddc > $OUT/linear_encode.log 2>&1
$DEC --decode $OUT/linear.ddc --out $OUT/linear_recon.npy

$ENC --out $OUT/neon.ddc --neon > $OUT/neon_encode.log 2>&1
$DEC --decode $OUT/neon.ddc --out $OUT/neon_recon.npy --neon

$ENC --out $OUT/hw.ddc --hw-norm > $OUT/hw_encode.log 2>&1
$DEC --decode $OUT/hw.ddc --out $OUT/hw_recon.npy
