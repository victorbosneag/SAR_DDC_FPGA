#!/usr/bin/env python3
# Snapshot the whole Vivado project (incl. .xpr, so the GUI sees every run) into
# results/<timestamp>/ and pack it as results/<timestamp>.tar.zst for transfer.

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

here = Path(__file__).resolve().parent
if shutil.which("zstd") is None:
    raise SystemExit("zstd not found on PATH: needed for the multithreaded tarball")

stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
out = here / "results" / stamp
project = out / "sar_ddc_zcu102"
shutil.copytree(str(here / "sar_ddc_zcu102"), str(project), symlinks=True)

status = subprocess.run([str(here / "run_status.sh"), str(project / "sar_ddc_zcu102.runs")],
                        stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
(out / "status.txt").write_text(status)

# Tar the snapshot
tarball = out.parent / (stamp + ".tar.zst")
subprocess.run(["tar", "-I", "zstd -T32", "-cf", str(tarball), "-C", str(out.parent), stamp],
               check=True)

print(status + "saved to " + str(out) + "\ntarball  " + str(tarball))
