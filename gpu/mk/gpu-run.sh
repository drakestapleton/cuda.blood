#!/bin/sh
# SPDX-License-Identifier: MIT
# Usage: gpu-run.sh LOG COMMAND...
# Run COMMAND with its error output in LOG. On a shared GPU the driver can be
# out of memory for a new context. That failure happens before anything runs, so
# only that one is waited out. Every other result is passed on unchanged.
[ "$#" -ge 2 ] || { echo "usage: gpu-run.sh LOG COMMAND..." >&2; exit 64; }
log=$1
shift
waited=0
while :; do
    "$@" 2> "$log"
    status=$?
    if [ "$status" -eq 0 ] || ! grep -Eq 'cuDevicePrimaryCtxRetain failed with error 2([^0-9]|$)' "$log"; then
        exit "$status"
    fi
    waited=$((waited + 1))
    [ "$waited" -le 60 ] || exit "$status"
    echo "gpu-run: no memory for a GPU context, attempt $waited" >&2
    sleep 5
done
