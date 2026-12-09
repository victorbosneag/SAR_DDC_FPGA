#!/usr/bin/env bash

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpr="${1:-$here/sar_ddc_zcu102/sar_ddc_zcu102.xpr}"
[[ -f "$xpr" ]] || { echo "project not found: $xpr" >&2; exit 1; }

set +u
export XILINXD_LICENSE_FILE=2100@172.24.65.53
source /opt/xilinx/vivado-2025.2/2025.2/Vivado/settings64.sh
set -u

cd "$here"
nohup vivado -mode batch -source "$here/impl_sweep.tcl" -tclargs "$xpr" \
    -log sweep.log -journal sweep.jou > sweep.out 2>&1 &
echo "started pid $! — follow with: tail -f $here/sweep.out"
