#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
# Open the floating bar on this Mac and connect it to the Spark.
# DROPLETS_HOST is the SSH name of the Spark (spark). DROPLETS_DIR is where this repository is there.
set -eu
cd "$(dirname "$0")"
HOST=${DROPLETS_HOST:-spark}
DIR=${DROPLETS_DIR:-workspace/cuda.blood}
PORT=${DROPLETS_PORT:-18710}
OUT=$(cd .. && pwd)/out
[ -x "$OUT/bar" ] || sh build.sh
ART=$(cd ../web/art && pwd)/d-cuda.webp

TMP=$(mktemp -d /tmp/droplets-bar.XXXXXX)
LINK=
cleanup() { exec 3>&- || true; [ -n "$LINK" ] && kill "$LINK" 2>/dev/null; ssh -S "$TMP/c" -O exit "$HOST" 2>/dev/null || true; rm -rf "${TMP:?}"; }
trap cleanup EXIT
trap 'exit 0' INT TERM HUP
mkfifo "$TMP/in"
ssh -M -S "$TMP/c" -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L "127.0.0.1:$PORT:127.0.0.1:$PORT" "$HOST" || { echo "bar: could not connect to $HOST" >&2; exit 1; }
ssh -T -S "$TMP/c" "$HOST" "DROPLETS_TIED=1 exec sh '$DIR/droplets/bar/spark.sh' --port $PORT" \
  < "$TMP/in" > "$TMP/out" &
LINK=$!
exec 3> "$TMP/in"
KEY=
i=0
while [ -z "$KEY" ]; do
  KEY=$(sed -n 's/^ready //p' "$TMP/out")
  [ -n "$KEY" ] && break
  if ! kill -0 "$LINK" 2>/dev/null || [ $i -gt 300 ]; then
    echo "bar: could not start the Spark half on $HOST in $DIR" >&2; exit 1
  fi
  i=$((i + 1)); sleep 0.2
done
"$OUT/bar" --key "$KEY" --port "$PORT" --art "$ART" "$@"
