#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2027 Drake Stapleton <drake@aienos.com>
# Start Droplets. Extra options go straight to the server; see ./out/droplets --help.
set -eu
cd "$(dirname "$0")"
HERE=$(pwd)
[ -x out/droplets ] || sh build.sh
[ -x /usr/bin/Xvfb ] || { echo "droplets: Xvfb is missing. On Ubuntu: sudo apt install xvfb" >&2; exit 1; }
RUN=$(mktemp -d /tmp/droplets.XXXXXX)
PID=
cleanup() { [ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; rm -rf "${RUN:?}"; }
trap cleanup EXIT
trap 'exit 0' INT TERM HUP

APPS=${DROPLETS_APPS:-}
if [ -z "$APPS" ]; then
  APPS=$RUN/apps; : > "$APPS"
  for b in google-chrome google-chrome-stable chromium chromium-browser; do
    if [ -x "/usr/bin/$b" ]; then
      C="$b --user-data-dir=\$XDG_RUNTIME_DIR/chrome-\$OMEGA_SEAT_ID --no-first-run --no-default-browser-check --disable-gpu --password-store=basic --disable-infobars --simulate-outdated-no-au='Tue, 31 Dec 2099 23:59:59 GMT' --window-position=0,0 --window-size=1024,640"
      echo "practice=exec $C --kiosk --app='file://$HERE/web/practice.html'" >> "$APPS"
      echo "notepad=exec $C --kiosk --app='file://$HERE/web/notepad.html'" >> "$APPS"
      echo "browser=exec $C --new-window about:blank" >> "$APPS"
      break
    fi
  done
  if [ ! -s "$APPS" ] && [ -x /usr/bin/xedit ]; then echo "editor=exec xedit -geometry 1024x640+0+0" >> "$APPS"; fi
  [ -s "$APPS" ] || { echo "droplets: install Chrome or Chromium, or list your own apps in DROPLETS_APPS" >&2; exit 1; }
fi
PORT=${DROPLETS_MODEL_PORT:-}
if [ -z "$PORT" ]; then
  PORT=18091
  if curl -s -m 2 -o /dev/null http://127.0.0.1:18090/v1/models 2>/dev/null; then PORT=18090; fi
fi
out/droplets --model-port "$PORT" --apps "$APPS" --web "$HERE/web" --run "$RUN" "$@" &
PID=$!
wait "$PID" || true
PID=
