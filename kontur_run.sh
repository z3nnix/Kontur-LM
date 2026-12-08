#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/z3nnix/Kontur-LM.git}"
REPO_DIR="${REPO_DIR:-$PWD/Kontur-LM}"
WORK_DIR="${WORK_DIR:-$PWD/kontur-run}"

if [ -d "$REPO_DIR/kontur-core" ]; then
	git -C "$REPO_DIR" pull --ff-only || true
else
	git clone "$REPO_URL" "$REPO_DIR"
fi

python "$REPO_DIR/kontur-core/kontur_launch.py" --repo-dir "$REPO_DIR" --work-dir "$WORK_DIR" "$@"
