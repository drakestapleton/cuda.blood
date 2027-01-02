#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
# Build the droplets server with the Omega compiler. Set OMC to choose one.
set -eu
cd "$(dirname "$0")"
OMC=${OMC:-$(command -v omc || true)}
[ -n "$OMC" ] || { echo "droplets: omc not found. Set OMC=/path/to/omega-mv/seed/out/omc" >&2; exit 1; }
mkdir -p out
{
  echo om2
  for f in seats/state seats/util seats/seat_core seats/x11_wire seats/proc \
           src/shot src/buf src/guard src/act src/net src/pilot src/web src/main; do
    cat "$f.om"; echo
  done
} > out/all.om
if ! OMC_DIAGNOSTICS=2 "$OMC" < out/all.om > out/droplets.new; then
  rm -f out/droplets.new; echo "droplets: build failed (source in out/all.om)" >&2; exit 1
fi
chmod +x out/droplets.new
mv out/droplets.new out/droplets
echo "built out/droplets"
