#!/usr/bin/env bash
# Replace vivado/sar_ddc_zcu102 with the project inside an archive from vivado/results/.
# Usage: vivado/replace_project.sh <archive.tar.zst> [-y]
# Accepted layouts (both produced by the save/sweep tooling):
#   sar_ddc_zcu102/...                      (e.g. sar_ddc_zcu102_local_<date>.tar.zst)
#   <timestamp>/sar_ddc_zcu102/...          (e.g. 2026-12-09_104325.tar.zst, + status.txt)
set -euo pipefail

ARCHIVE=${1:-}
ASSUME_YES=${2:-}
[[ -n "$ARCHIVE" && -f "$ARCHIVE" ]] || { echo "usage: $0 <archive.tar.zst> [-y]" >&2; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=sar_ddc_zcu102
TARGET="$HERE/$NAME"
STAGE=$(mktemp -d "$HERE/.${NAME}.stage.XXXXXX")   # same filesystem -> atomic mv
trap 'rm -rf "$STAGE"' EXIT

echo "Extracting $ARCHIVE (large; this takes a while) ..."
tar -xf "$ARCHIVE" -C "$STAGE"

if [[ -f "$STAGE/$NAME/$NAME.xpr" ]]; then
    SRC="$STAGE/$NAME"
else
    mapfile -t CANDS < <(compgen -G "$STAGE/*/$NAME/$NAME.xpr" || true)
    [[ ${#CANDS[@]} -eq 1 ]] \
        || { echo "error: expected $NAME/ or <dir>/$NAME/ (with $NAME.xpr) in archive; nothing changed" >&2; exit 1; }
    SRC=$(dirname "${CANDS[0]}")
fi

if [[ -e "$TARGET" && "$ASSUME_YES" != "-y" ]]; then
    read -r -p "This DELETES $TARGET and replaces it. Continue? [y/N] " ans
    [[ "$ans" == [yY]* ]] || { echo "aborted"; exit 1; }
fi

rm -rf "$TARGET"
mv "$SRC" "$TARGET"
echo "Replaced $TARGET"
