#!/bin/sh
# SPDX-License-Identifier: MIT
# Usage: primitives-gpu-run.sh LOG COMMAND...
# Run COMMAND with its error output in LOG. On a shared GPU the driver can be
# out of memory for a new context. That failure happens before anything runs, so
# only that one is waited out. Every other result is passed on unchanged.
log=$1
shift
waited=0
while :; do
    "$@" 2> "$log"
    status=$?
    if [ "$status" -eq 0 ] || ! grep -Fq 'cuDevicePrimaryCtxRetain failed with error 2' "$log"; then
        exit "$status"
    fi
    waited=$((waited + 1))
    [ "$waited" -le 60 ] || exit "$status"
    echo "primitives-gpu-run: no memory for a GPU context, attempt $waited" >&2
    sleep 5
done
