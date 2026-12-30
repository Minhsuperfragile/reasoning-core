#!/usr/bin/env bash
# Unpack the archives downloaded from Google Drive (link in README.md) at the repo root and check every file.
# Usage: bash scripts/unpack_assets.sh FOLDER      FOLDER holds data.tar.gz and/or tcore-models.tar with planted-granite.tar
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: bash scripts/unpack_assets.sh FOLDER" >&2; exit 2; }
FROM=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."

if [ -f "$FROM/data.tar.gz" ]; then
  tar -xzf "$FROM/data.tar.gz"
  sha256sum -c --quiet scripts/data.sha256 && echo "data ok"
fi
if [ -f "$FROM/tcore-models.tar" ] && [ -f "$FROM/planted-granite.tar" ]; then
  tar -xf "$FROM/tcore-models.tar"
  tar -xf "$FROM/planted-granite.tar"
  sha256sum -c --quiet scripts/models.sha256 && echo "models ok"
fi
