#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Verification & negative-control test suite for pure-Omega omega_vs_blood renderer + SFX synth.
set -eu
unset CDPATH

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
OMC=""
if [ "$#" -ne 0 ]; then
  [ "$#" -eq 2 ] && [ "$1" = --omc ] && [ -n "$2" ] || { echo "Usage: $0 [--omc PATH]" >&2; exit 2; }
  OMC="$2"
fi
for tool in ffprobe sha256sum cmp tail wc grep sed; do
  command -v "$tool" >/dev/null || { echo "ERROR: missing $tool" >&2; exit 2; }
done
WORK=$(mktemp -d -- "${TMPDIR:-/tmp}/render-test.XXXXXXXX")
trap 'rm -rf -- "${WORK:?}"' EXIT
if [ -z "$OMC" ]; then
  pin=$(sed -n 's/^EXPECTED_SEED_OMC_LINUX_SHA="\([0-9a-f]\{64\}\)"$/\1/p' "$ROOT/repro.sh")
  OMC="$WORK/omc"
  cp -- "$ROOT/seed/out/omc" "$OMC"
  actual=$(sha256sum < "$OMC")
  [ "${actual%% *}" = "$pin" ] || { echo "ERROR: omc SHA-256 mismatch" >&2; exit 2; }
fi
case "$OMC" in */*) ;; *) OMC="./$OMC" ;; esac
[ -f "$OMC" ] && [ -x "$OMC" ] || { echo "ERROR: omc not executable at $OMC" >&2; exit 2; }

digest() {
  line=$(sha256sum < "$1") || return 1
  printf '%s\n' "${line%% *}"
}

echo "[test] 1. Compile pure-Omega synth_sfx and render_video..."
"$OMC" < "$DIR/synth_sfx.om" > "$WORK/synth_sfx"
chmod +x "$WORK/synth_sfx"
cat "$DIR/01_state.om" "$DIR/02_math_gfx.om" "$DIR/03_ttf.om" \
    "$DIR/04_scenes_a.om" "$DIR/05_scenes_b.om" "$DIR/06_main.om" \
    > "$WORK/render_video.combined.om"
"$OMC" < "$WORK/render_video.combined.om" > "$WORK/render_video"
chmod +x "$WORK/render_video"

echo "[test] 2. WAV determinism & 48kHz stereo 38.0s contract..."
"$WORK/synth_sfx" "$DIR/placeholder_metrics.tsv" > "$WORK/sfx1.wav"
"$WORK/synth_sfx" "$DIR/placeholder_metrics.tsv" > "$WORK/sfx2.wav"
h1=$(digest "$WORK/sfx1.wav")
h2=$(digest "$WORK/sfx2.wav")
[ "$(wc -c < "$WORK/sfx1.wav")" -eq 7296044 ] || { echo "FAIL: WAV length" >&2; exit 1; }
[ "$h1" = "$h2" ] || { echo "FAIL: WAV non-deterministic ($h1 != $h2)" >&2; exit 1; }
wav_info="$(ffprobe -v error -show_entries format=duration -show_entries stream=codec_name,sample_rate,channels -of compact "$WORK/sfx1.wav")"
echo "$wav_info" | grep -q "codec_name=pcm_s16le" || { echo "FAIL: bad WAV codec: $wav_info" >&2; exit 1; }
echo "$wav_info" | grep -q "sample_rate=48000" || { echo "FAIL: bad WAV sample_rate: $wav_info" >&2; exit 1; }
echo "$wav_info" | grep -q "channels=2" || { echo "FAIL: bad WAV channels: $wav_info" >&2; exit 1; }
echo "$wav_info" | grep -Fq "duration=38.000000" || { echo "FAIL: bad WAV duration: $wav_info" >&2; exit 1; }
echo "  PASS WAV deterministic sha256=${h1} (48kHz stereo 38.0s)"

echo "[test] 3. Frame determinism & static-cache bit-exact equivalence..."
"$WORK/render_video" --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 480 --ppm "$WORK/f480_a.ppm"
"$WORK/render_video" --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 480 --ppm "$WORK/f480_b.ppm"
ha=$(digest "$WORK/f480_a.ppm")
hb=$(digest "$WORK/f480_b.ppm")
[ "$(wc -c < "$WORK/f480_a.ppm")" -eq 6220817 ] || { echo "FAIL: PPM length" >&2; exit 1; }
[ "$ha" = "$hb" ] || { echo "FAIL: frame 480 non-deterministic" >&2; exit 1; }
# Compare streamed frame 430 (spanning dynamic slam 420..427 into cached static plateau 428..430) vs fresh single-frame 430
"$WORK/render_video" --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 430 --ppm "$WORK/f430_single.ppm"
tail -c 6220800 "$WORK/f430_single.ppm" > "$WORK/f430_single.rgb"
"$WORK/render_video" --workers 1 --start 420 --end 431 --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" > "$WORK/stream.rgb"
[ "$(wc -c < "$WORK/stream.rgb")" -eq 68428800 ] || { echo "FAIL: stream length" >&2; exit 1; }
tail -c 6220800 "$WORK/stream.rgb" > "$WORK/f430_stream.rgb"
hs1=$(digest "$WORK/f430_single.rgb")
hs2=$(digest "$WORK/f430_stream.rgb")
"$WORK/render_video" --workers 2 --start 420 --end 431 --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" > "$WORK/parallel.rgb"
cmp "$WORK/stream.rgb" "$WORK/parallel.rgb"
[ "$hs1" = "$hs2" ] || { echo "FAIL: static cache mismatch ($hs1 != $hs2)" >&2; exit 1; }
echo "  PASS frame determinism & static-cache bit-exactness ($hs1)"

echo "[test] 4. Data-driven metrics reactivity (mutated TSV + no data_badge)..."
cat <<'EOF' > "$WORK/alt_metrics.tsv"
blood_kb	999
omega_kb	111
attn_blood_ms	12.00
attn_omega_ms	2.00
compile_blood_ms	4000
compile_omega_ms	50
toks_blood	200
toks_omega	500
demo_toks	350
demo_ms_step	22.8
chip_name	Apple M2
repo_url	github.com/drakestapleton/omega-compiler
omega_ver	Omega 2.1
EOF
sed 's/^omega_kb.*/omega_kb\t111/' "$DIR/placeholder_metrics.tsv" > "$WORK/size.tsv"
"$WORK/render_video" --metrics "$WORK/size.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 480 --ppm "$WORK/f480_alt.ppm"
halt=$(digest "$WORK/f480_alt.ppm")
[ "$ha" != "$halt" ] || { echo "FAIL: mutated metrics.tsv produced identical frame!" >&2; exit 1; }
# Also verify Beat 7 & Beat 8 COLD COMPILE dials/slam react dynamically to compile_*_ms
"$WORK/render_video" --metrics "$DIR/placeholder_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 960 --ppm "$WORK/f960_def.ppm"
sed 's/^compile_omega_ms.*/compile_omega_ms\t50/' "$DIR/placeholder_metrics.tsv" > "$WORK/compile.tsv"
"$WORK/render_video" --metrics "$WORK/compile.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 960 --ppm "$WORK/f960_alt.ppm"
h960a=$(digest "$WORK/f960_def.ppm")
h960b=$(digest "$WORK/f960_alt.ppm")
[ "$h960a" != "$h960b" ] || { echo "FAIL: mutated compile_*_ms produced identical Beat 8 frame!" >&2; exit 1; }
# Only the badge differs between these inputs.
printf 'data_badge\tPREVIEW\n' > "$WORK/badge.tsv"
cat "$WORK/alt_metrics.tsv" >> "$WORK/badge.tsv"
"$WORK/render_video" --metrics "$WORK/alt_metrics.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 2100 --ppm "$WORK/f2100_nobadge.ppm"
"$WORK/render_video" --metrics "$WORK/badge.tsv" --demo "$DIR/placeholder_demo_capture.txt" --frame 2100 --ppm "$WORK/f2100_badge.ppm"
hnb=$(digest "$WORK/f2100_nobadge.ppm")
hbd=$(digest "$WORK/f2100_badge.ppm")
[ "$hnb" != "$hbd" ] || { echo "FAIL: data_badge omission did not change finale frame!" >&2; exit 1; }
echo "  PASS data-driven TSV reactivity & clean release-mode badge removal"

echo "[test] 5. Negative controls (missing metrics / missing demo must fail non-zero)..."
set +e
"$WORK/render_video" --metrics "$WORK/does_not_exist.tsv" --frame 0 --ppm "$WORK/neg1.ppm"
rc1=$?
"$WORK/render_video" --metrics "$DIR/placeholder_metrics.tsv" --demo "$WORK/does_not_exist.txt" --frame 0 --ppm "$WORK/neg2.ppm"
rc2=$?
set -e
[ "$rc1" -eq 11 ] || { echo "FAIL: missing metrics returned rc=$rc1 (expected 11)" >&2; exit 1; }
[ "$rc2" -eq 12 ] || { echo "FAIL: missing demo returned rc=$rc2 (expected 12)" >&2; exit 1; }
echo "  PASS negative controls (missing metrics rc=11, missing demo rc=12)"

echo "[test] 6. Reject incomplete inputs and invalid frame ranges..."
expect_status() {
  expected=$1
  shift
  rc=0
  "$@" >/dev/null || rc=$?
  [ "$rc" -eq "$expected" ] || { echo "FAIL: $* returned $rc, expected $expected" >&2; exit 1; }
}
: > "$WORK/empty"
expect_status 11 "$WORK/synth_sfx" "$WORK/absent"
expect_status 11 "$WORK/synth_sfx" "$WORK/empty"
expect_status 11 "$WORK/render_video" --metrics "$WORK/empty" --frame 480
expect_status 12 "$WORK/render_video" --demo "$WORK/empty" --frame 480
expect_status 2 "$WORK/render_video" --frame nope
expect_status 2 "$WORK/render_video" --start 5 --end 4
expect_status 2 "$WORK/render_video" --frame 2280
expect_status 2 "$WORK/render_video" --workers 0 --frame 480
sed '/^compile_omega_ms/d' "$WORK/alt_metrics.tsv" > "$WORK/incomplete.tsv"
printf 'ttft_omega_ms\t479.4\n' >> "$WORK/incomplete.tsv"
expect_status 11 "$WORK/render_video" --metrics "$WORK/incomplete.tsv" --frame 960
expect_status 11 "$WORK/synth_sfx" "$WORK/incomplete.tsv"
echo "ALL RENDER TESTS PASS (6/6)"
