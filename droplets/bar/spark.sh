#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
# Start the Spark half of the floating bar. start.sh runs this over SSH.
set -eu
cd "$(dirname "$0")"
HERE=$(pwd)
OUT=$(cd .. && pwd)/out
[ -x "$OUT/bar-brain" ] || sh build.sh
RUN=$(mktemp -d /tmp/droplets-bar.XXXXXX)
PID=
cleanup() { [ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; rm -rf "${RUN:?}"; }
trap cleanup EXIT
trap 'exit 0' INT TERM HUP

MODEL=${DROPLETS_MODEL_PORT:-}
if [ -z "$MODEL" ]; then
  MODEL=18091
  if curl -s -m 2 -o /dev/null http://127.0.0.1:18090/v1/models 2>/dev/null; then MODEL=18090; fi
fi
WEIGHTS=${DROPLETS_WHISPER:-$HOME/.local/share/omega-voice/whisper}
if [ -f "$WEIGHTS/model.safetensors" ] && [ -f "$WEIGHTS/vocab.json" ]; then
  set -- --ear "$OUT/bar-ear" --weights "$WEIGHTS" "$@"
fi
exec 3<&0
"$OUT/bar-brain" --run "$RUN" --model-port "$MODEL" "$@" </dev/null 3<&- &
PID=$!
# When the Mac side goes away, so does this.
if [ -n "${DROPLETS_TIED:-}" ]; then
  (cat >/dev/null; kill "$PID" 2>/dev/null) <&3 &
fi
wait "$PID" || true
PID=
