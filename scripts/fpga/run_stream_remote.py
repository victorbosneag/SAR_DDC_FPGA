#!/usr/bin/env python3
"""run_stream_remote.py — encode + decode a tile on the board over ssh, then score it on the host.
From Python: ``run_stream_remote(label, enc_flags=..., ...)`` returns the scores dict.
"""

import argparse
import hashlib
import json
import posixpath
import shlex
import subprocess
import sys
from concurrent.futures import Executor, Future
from pathlib import Path
from typing import List, Optional, Union

import rootutils

TILE_NAME = "full_scene_i16.npy"
root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from scripts.evaluation.score_norm_compare import score_pair, tile_amplitude  # noqa: E402
from scripts.evaluation.stitch_ddc import stitch  # noqa: E402

DEFAULT_FLAGS = "--p0 --fanout --windowed --prefetch --entropy --overlap 2 --threads 3 --hw-norm"


def config_args(ssh_config: Optional[Union[str, Path]]) -> List[str]:
    """``-F <file>`` for ssh/scp, or nothing (None) to use the user's own ssh config."""
    return ["-F", str(ssh_config)] if ssh_config is not None else []


def ssh(host: str, remote_cmd: str, ssh_config: Optional[Union[str, Path]] = None) -> None:
    """Run ``remote_cmd`` on the board; raise on non-zero exit. Output streams to the terminal."""
    print(f"[ssh {host}] {remote_cmd}", flush=True)
    subprocess.run(["ssh", *config_args(ssh_config), host, remote_cmd], check=True)


def scp_from(host: str, remote: str, local: Path, ssh_config: Optional[Union[str, Path]] = None) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    print(f"[scp] {host}:{remote} -> {local}", flush=True)
    subprocess.run(["scp", *config_args(ssh_config), f"{host}:{remote}", str(local)], check=True)


def decode_flags(enc_flags: List[str]) -> List[str]:
    """Flags the decode run needs: only the normalization method (--neon); decode has no HW path."""
    return ["--neon"] if "--neon" in enc_flags else []


def run_board(
    label: str,
    flags: List[str],
    host: str,
    board_dir: str,
    model: str,
    board_tile: str,
    board_out: str,
    out: Path,
    warm_tile: bool = False,
    ssh_config: Optional[Union[str, Path]] = None,
    encode_only: bool = False,
) -> None:
    """Board phase: encode, decode, copy the three result files into ``out``. Must stay serial across runs.
    ``encode_only``: no decode, so only the .ddc and the encode JSON are copied back.

    ``board_out`` is relative to ``board_dir`` or absolute (e.g. ``/tmp/...``, a tmpfs on the board).
    ``warm_tile``: read the tile to /dev/null first, so the encode reads it from the page cache, not the SD card.
    This label's previous outputs are deleted first: on a tmpfs they occupy RAM the page cache needs for the tile."""
    m, bo = model, board_out
    ddc, recon, js = f"{bo}/{label}.ddc", f"{bo}/{label}_recon.npy", f"{bo}/{label}_encode.json"
    base = f"build_cpp/stream_pipeline --xmodel {m}/*.xmodel --params {m}/entropy_params"
    enc = " ".join([base, f"--manifest {m}/manifest.json", f"--tile {board_tile}", f"--out {ddc}",
                    f"--json {js}", *map(shlex.quote, flags)])
    dec = " ".join([base, f"--decode {ddc}", f"--out {recon}", *decode_flags(flags)])
    warm = f"cat {shlex.quote(board_tile)} > /dev/null; " if warm_tile else ""
    clean = f"rm -f {ddc} {recon} {js}; "
    ssh(host, f"set -e; cd {shlex.quote(board_dir)}; mkdir -p {bo}; {clean}{warm}{enc}", ssh_config)
    names = [f"{label}_encode.json", f"{label}.ddc"]
    if not encode_only:
        ssh(host, f"set -e; cd {shlex.quote(board_dir)}; {dec}", ssh_config)
        names.append(f"{label}_recon.npy")
    for name in names:
        scp_from(host, posixpath.join(board_dir, bo, name), out / name, ssh_config)  # absolute bo overrides board_dir
    # sidecar, so the hash outlives the .ddc (clean_stream_sweep.sh deletes those)
    digest = hashlib.sha256((out / f"{label}.ddc").read_bytes()).hexdigest()
    (out / f"{label}.ddc.sha256").write_text(f"{digest}  {label}.ddc\n")


def score_run(label: str, enc_flags: str, tile: Union[str, Path], out: Path) -> dict:
    """Host phase: stitch + score the files in ``out`` and write ``<label>_scores.json``. No board access."""
    for name in (f"{label}.ddc", f"{label}_recon.npy"):
        if not (out / name).exists():
            raise FileNotFoundError(out / name)

    recon_full, _ = stitch(str(out / f"{label}.ddc"), str(out / f"{label}_recon.npy"))
    scores = score_pair(recon_full, tile_amplitude(Path(tile)))
    scores["label"] = label
    scores["enc_flags"] = enc_flags
    enc_json = out / f"{label}_encode.json"
    if enc_json.exists():
        scores["encode_report"] = json.loads(enc_json.read_text())
    (out / f"{label}_scores.json").write_text(json.dumps(scores, indent=2))
    print(f"[score] {label}: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items() if isinstance(v, float)))
    print(f"[score] wrote {out / f'{label}_scores.json'}", flush=True)
    return scores


def report_run(label: str, enc_flags: str, out: Path) -> dict:
    """Host phase of an encode-only run: the encode report, no stitching or scoring."""
    enc_json = out / f"{label}_encode.json"
    if not enc_json.exists():
        raise FileNotFoundError(enc_json)
    return {"label": label, "enc_flags": enc_flags, "encode_report": json.loads(enc_json.read_text())}


def run_stream_remote(
    label: str,
    enc_flags: str = DEFAULT_FLAGS,
    host: str = "caps-fpga",
    board_dir: str = "/root/SAR_DDC",
    model: str = "active_model",
    board_tile: str = "data/stream_tile_1k_i16.npy",
    board_out: str = "stream_remote",
    tile: Union[str, Path] = root / "data/" / TILE_NAME,
    out_dir: Union[str, Path] = root / "results/stream_remote",
    skip_board: bool = False,
    executor: Optional[Executor] = None,
    warm_tile: bool = False,
    ssh_config: Optional[Union[str, Path]] = None,
    encode_only: bool = False,
) -> Union[dict, "Future[dict]"]:
    """Encode + decode on the board, copy back, stitch and score.

    Returns the scores dict, or — when ``executor`` is given — a Future of it: the board phase still runs
    (and blocks) in the caller, but stitching/scoring is submitted to ``executor`` so the host works on
    run N while the board already runs N+1. Use a single-worker executor to keep host scoring ordered;
    call ``.result()`` on the futures to surface scoring errors.

    label: run name; prefixes every output file.
    enc_flags: extra stream_pipeline flags for the encode (``--json`` is added automatically).
    host / board_dir: ssh alias and project dir on the board.
    model / board_tile / board_out: model dir, tile and output dir on the board (relative to board_dir;
        board_out may also be absolute, e.g. a /tmp tmpfs to keep SD-card write speed out of the timing).
    tile: host copy of the input tile (scoring reference).
    out_dir: host output dir.
    skip_board: reuse files already in out_dir (score only).
    warm_tile: read the board tile to /dev/null before the encode (page-cache warm-up), so SD-card read
        speed does not enter the timing. Leave off to measure the cold SD read (e.g. --windowed without --prefetch).
    ssh_config: ssh config file passed to ssh and scp as ``-F``; None (default) uses the user's own ssh config.
    encode_only: performance run: skip decode, stitching and scoring; the .ddc and encode JSON are still copied
        back. The returned dict holds only label, enc_flags and encode_report, and no ``<label>_scores.json``
        is written.
    """
    out = Path(out_dir)
    flags = shlex.split(enc_flags)
    if "--json" in flags:
        raise ValueError("--json is added automatically; drop it from enc_flags")

    if not skip_board:
        run_board(label, flags, host, board_dir, model, board_tile, board_out, out,
                  warm_tile=warm_tile, ssh_config=ssh_config, encode_only=encode_only)

    host_fn, args = (report_run, (label, enc_flags, out)) if encode_only else (score_run, (label, enc_flags, tile, out))
    if executor is not None:
        return executor.submit(host_fn, *args)
    return host_fn(*args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="run name; prefixes every output file")
    ap.add_argument("--enc-flags", default=DEFAULT_FLAGS, help="extra stream_pipeline flags for the encode")
    ap.add_argument("--host", default="caps-fpga", help="ssh host alias")
    ap.add_argument("--ssh-config", default=None, help="ssh config file, passed to ssh and scp as -F (default: your own ~/.ssh/config)")
    ap.add_argument("--board-dir", default="/root/SAR_DDC", help="project dir on the board")
    ap.add_argument("--model", default="active_model", help="model dir on the board (relative to --board-dir)")
    ap.add_argument("--board-tile", default="data/stream_tile_1k_i16.npy", help="tile on the board")
    ap.add_argument("--board-out", default="stream_remote", help="output dir on the board (relative to --board-dir, or absolute)")
    ap.add_argument("--tile", default=str(root / "data/stream_tile_1k_i16.npy"), help="host copy of the tile (reference)")
    ap.add_argument("--out-dir", default=str(root / "results/stream_remote"), help="host output dir")
    ap.add_argument("--skip-board", action="store_true", help="reuse files already in --out-dir (score only)")
    ap.add_argument("--encode-only", action="store_true", help="performance only: no decode, no scoring")
    ap.add_argument("--warm-tile", action="store_true", help="read the board tile to /dev/null before the encode (warm page cache)")
    a = ap.parse_args()
    try:
        run_stream_remote(
            a.label, enc_flags=a.enc_flags, host=a.host, board_dir=a.board_dir, model=a.model,
            board_tile=a.board_tile, board_out=a.board_out, tile=a.tile, out_dir=a.out_dir,
            skip_board=a.skip_board, warm_tile=a.warm_tile, ssh_config=a.ssh_config, encode_only=a.encode_only,
        )
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
