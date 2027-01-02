#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
# Build the floating bar. On Linux this builds the Spark half, the speech reader and the Mac app.
# On a Mac it builds the Mac app. Set OMC to choose the Omega compiler.
set -eu
cd "$(dirname "$0")"
OMC=${OMC:-$(command -v omc || true)}
[ -n "$OMC" ] || { echo "bar: omc not found. Set OMC=/path/to/omega-mv/seed/out/omc" >&2; exit 1; }
OUT=../out
mkdir -p $OUT
build() {
  name=$1
  if ! OMC_DIAGNOSTICS=2 "$OMC" < $OUT/$name.om > $OUT/$name.new; then
    rm -f $OUT/$name.new; echo "bar: build failed (source in droplets/out/$name.om)" >&2; exit 1
  fi
  chmod +x $OUT/$name.new
  mv $OUT/$name.new $OUT/$name
  echo "built droplets/out/$name"
}
join() { for f in "$@"; do cat "$f.om"; echo; done; }
if [ "$(uname -s)" = Linux ]; then
  { echo om2; join ../src/buf send ../src/net bar_png ../src/guard brain; } > $OUT/bar-brain.om
  build bar-brain
  { echo om2; join voice/listen-data voice/math voice/host; sed '/^om2$/d' voice/listen-core.om; join voice/listen; } > $OUT/bar-ear.om
  build bar-ear
fi
{ join mac/noca_ffi ../src/buf send ../src/net mac/ffi mac/noca_mac mac/axs mac/ui mac/main; } > $OUT/bar.om
build bar
