#!/usr/bin/env bash
# Renderiza cada diagrama HTML a PNG (2x) con Chrome headless.
# Uso: ./diagrams/render.sh [nombre_sin_extension]
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
mkdir -p "$DIR/png" "$DIR/../public/diagrams"
for f in "$DIR"/src/${1:-0}*.html; do
  name="$(basename "$f" .html)"
  SIZE=$(grep -oE 'width: [0-9]+, height: [0-9]+' "$f" | head -1)
  W=$(echo "$SIZE" | grep -oE '[0-9]+' | sed -n 1p)
  H=$(echo "$SIZE" | grep -oE '[0-9]+' | sed -n 2p)
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$W,$H" --virtual-time-budget=4000 --screenshot="$DIR/png/$name.png" "file://$f" >/dev/null 2>&1
  cp "$DIR/png/$name.png" "$DIR/../public/diagrams/$name.png"
  echo "ok  $name.png (${W}x${H} @2x)"
done
