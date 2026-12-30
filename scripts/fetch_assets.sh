#!/usr/bin/env bash
# Download the trained models and the data of release v1.0, unpack them at the repo root and check them.
# Usage: bash scripts/fetch_assets.sh [data] [models]      (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=Minhsuperfragile/reasoning-core
TAG=v1.0
URL="https://github.com/Minhsuperfragile/reasoning-core/releases/download/$TAG"

[ $# -gt 0 ] || set -- data models
FILES=()
SUMS=()
for what in "$@"; do
  case "$what" in
    data)   FILES+=(data.tar.gz data.sha256); SUMS+=(data.sha256) ;;
    models) FILES+=(tcore-models.tar planted-granite.tar models.sha256); SUMS+=(models.sha256) ;;
    *) echo "usage: bash scripts/fetch_assets.sh [data] [models]" >&2; exit 2 ;;
  esac
done

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

for f in "${FILES[@]}"; do
  echo "downloading $f"
  if command -v gh >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO" --pattern "$f" --dir "$TMP"
  else
    curl -fL --retry 3 -o "$TMP/$f" "$URL/$f"
  fi
done

for f in "${FILES[@]}"; do
  case "$f" in
    *.tar|*.tar.gz) echo "unpacking $f"; tar -xf "$TMP/$f" ;;
  esac
done

for s in "${SUMS[@]}"; do
  echo "checking $s"
  sha256sum -c --quiet "$TMP/$s"
done
echo "done"
