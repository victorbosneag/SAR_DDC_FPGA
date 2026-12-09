#!/usr/bin/env bash
# Progress of each impl_sw_* run: current step, latest WNS, current phase.
# runme.log keeps older sweeps above the current one, so only the last session is read.
# Usage: ./run_status.sh [runs_dir]   (default: the project's .runs next to this script)
cd "${1:-$(dirname "$0")/sar_ddc_zcu102/sar_ddc_zcu102.runs}" || exit 1
for r in impl_sw_*; do
    log=$(tac "$r/runme.log" | sed '/Start of session/q' | tac)
    step=$(grep -oP '^Command: \K\w+_design' <<<"$log" | tail -1)
    grep -q 'Exiting Vivado' <<<"$log" && step=done
    grep -q '^ERROR' <<<"$log" && step=ERROR
    wns=$(grep -oP 'WNS=\s*-?[\d.]+' <<<"$log" | tail -1)
    phase=$(grep '^Phase' <<<"$log" | grep -v Checksum | tail -1)
    printf '%-12s %-28s %-11s %s\n' "${r#impl_sw_}" "$step" "${wns:--}" "${phase:0:50}"
done
