#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Build and render the 38-second, 1920x1080 @ 60fps omega_vs_blood.mp4 mirror video
# and procedural 48 kHz stereo SFX track in 100% pure seeded Omega (.om) + ffmpeg.
#
# Usage:
#   sh examples/macos/omega-vs-blood/render/build_video.sh \
#       [--metrics path/to/metrics.tsv] \
#       [--demo path/to/demo_capture.txt] \
#       [--out path/to/omega_vs_blood.mp4] \
#       [--workers 12] \
#       [--keyframes path/to/keyframes_dir] \
#       [--work /tmp/omega-vs-blood-render]
set -eu

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../../../.." && pwd)"
PARENT="$(cd "$DIR/.." && pwd)"
OMC="$ROOT/seed/out/omc"

METRICS=""
DEMO=""
OUT_MP4="$PARENT/omega_vs_blood.mp4"
WORK="/tmp/omega-vs-blood-render"
WORKERS=12
KEYFRAMES=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --metrics) METRICS="$2"; shift 2 ;;
    --demo) DEMO="$2"; shift 2 ;;
    --out) OUT_MP4="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --keyframes) KEYFRAMES="$2"; shift 2 ;;
    --omc) OMC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$METRICS" ]; then
  if [ -f "$PARENT/metrics.tsv" ]; then
    METRICS="$PARENT/metrics.tsv"
    echo "[build_video] Using live metrics: $METRICS"
  else
    METRICS="$DIR/placeholder_metrics.tsv"
    echo "[build_video] NOTICE: $PARENT/metrics.tsv not found; using PLACEHOLDER metrics: $METRICS"
  fi
fi

if [ -z "$DEMO" ]; then
  if [ -f "$PARENT/demo_capture.txt" ]; then
    DEMO="$PARENT/demo_capture.txt"
    echo "[build_video] Using live demo capture: $DEMO"
  else
    DEMO="$DIR/placeholder_demo_capture.txt"
    echo "[build_video] NOTICE: $PARENT/demo_capture.txt not found; using PLACEHOLDER demo capture: $DEMO"
  fi
fi

[ -x "$OMC" ] || { echo "ERROR: omc not executable at $OMC" >&2; exit 2; }
[ -f "$METRICS" ] || { echo "ERROR: metrics file not found: $METRICS" >&2; exit 2; }
[ -f "$DEMO" ] || { echo "ERROR: demo capture file not found: $DEMO" >&2; exit 2; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ERROR: ffmpeg not found on PATH" >&2; exit 2; }
command -v ffprobe >/dev/null 2>&1 || { echo "ERROR: ffprobe not found on PATH" >&2; exit 2; }

mkdir -p "$WORK" "$(dirname "$OUT_MP4")"

t_start=$(date +%s%3N)

# 1. Compile pure seeded OM-2 procedural SFX synthesizer
echo "[1/4] Compiling synth_sfx.om with $OMC ..."
"$OMC" < "$DIR/synth_sfx.om" > "$WORK/synth_sfx"
chmod +x "$WORK/synth_sfx"

# 2. Concatenate and compile pure seeded OM-2 1080p60 frame renderer
echo "[2/4] Compiling 1080p60 pure-Omega frame renderer (6 modules) ..."
cat \
  "$DIR/01_state.om" \
  "$DIR/02_math_gfx.om" \
  "$DIR/03_ttf.om" \
  "$DIR/04_scenes_a.om" \
  "$DIR/05_scenes_b.om" \
  "$DIR/06_main.om" \
  > "$WORK/render_video.combined.om"
"$OMC" < "$WORK/render_video.combined.om" > "$WORK/render_video"
chmod +x "$WORK/render_video"

t_compiled=$(date +%s%3N)
echo "      Compiled both binaries in $((t_compiled - t_start)) ms"

# 3. Synthesize 38.0s 48 kHz 16-bit Stereo WAV soundtrack + SFX
echo "[3/4] Synthesizing 38.0s 48 kHz stereo WAV SFX track ..."
"$WORK/synth_sfx" "$METRICS" > "$WORK/sfx.wav"
t_sfx=$(date +%s%3N)
echo "      WAV synthesized in $((t_sfx - t_compiled)) ms ($(ls -lh "$WORK/sfx.wav" | awk '{print $5}'))"

# 4. Render 2,280 frames (1920x1080 RGB24 @ 60fps) across 10 balanced parallel pipelines -> lossless concat + AAC mux
echo "[4/4] Rendering 2,280 frames (1920x1080 @ 60fps, 10 parallel pipelines) -> $OUT_MP4 ..."
SEG_LIST="$WORK/segments.txt"
: > "$SEG_LIST"
render_seg() {
  seg_id="$1"
  f0="$2"
  f1="$3"
  seg_mp4="$WORK/seg_${seg_id}.mp4"
  "$WORK/render_video" --workers 1 --start "$f0" --end "$f1" --metrics "$METRICS" --demo "$DEMO" \
    | ffmpeg -y -loglevel error \
        -f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 60 -i - \
        -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 2 \
        -video_track_timescale 15360 \
        -color_primaries bt709 -color_trc bt709 -colorspace bt709 \
        "$seg_mp4"
}

render_seg 0 0 300 & p0=$!
render_seg 1 300 540 & p1=$!
render_seg 2 540 780 & p2=$!
render_seg 3 780 1020 & p3=$!
render_seg 4 1020 1260 & p4=$!
render_seg 5 1260 1500 & p5=$!
render_seg 6 1500 1680 & p6=$!
render_seg 7 1680 1860 & p7=$!
render_seg 8 1860 2070 & p8=$!
render_seg 9 2070 2280 & p9=$!

wait "$p0" "$p1" "$p2" "$p3" "$p4" "$p5" "$p6" "$p7" "$p8" "$p9"

for i in 0 1 2 3 4 5 6 7 8 9; do
  printf "file '%s/seg_%s.mp4'\n" "$WORK" "$i" >> "$SEG_LIST"
done

ffmpeg -y -loglevel error \
  -f concat -safe 0 -i "$SEG_LIST" \
  -i "$WORK/sfx.wav" \
  -map 0:v:0 -map 1:a:0 \
  -c:v copy \
  -c:a aac -b:a 192k \
  -movflags +faststart \
  -shortest \
  "$OUT_MP4"

t_end=$(date +%s%3N)
render_ms=$((t_end - t_sfx))
total_ms=$((t_end - t_start))

echo "[DONE] Render+encode: ${render_ms} ms | Total pipeline: ${total_ms} ms"
ls -lh "$OUT_MP4"
ffprobe -v error -show_entries format=duration,size,bit_rate -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels -of compact "$OUT_MP4"

if [ -n "$KEYFRAMES" ]; then
  mkdir -p "$KEYFRAMES"
  echo "[keyframes] Extracting beat keyframes into $KEYFRAMES ..."
  for pair in \
    "0.75:beat01_slam_clean" \
    "1.50:beat01_slam_shear" \
    "3.33:beat02_hero_sq" \
    "6.58:beat03_binsize" \
    "8.00:beat04_smaller" \
    "10.25:beat05_attn" \
    "12.00:beat06_attn_slam" \
    "14.00:beat07_ttft" \
    "16.00:beat08_ttft_slam" \
    "20.17:beat09_agents16" \
    "22.00:beat10_agents_slam" \
    "24.00:beat11_globe" \
    "25.92:beat12_term_type" \
    "29.67:beat12_term_8pane" \
    "35.00:beat13_finale"
  do
    ts="${pair%%:*}"
    name="${pair##*:}"
    ffmpeg -y -loglevel error -ss "$ts" -i "$OUT_MP4" -frames:v 1 "$KEYFRAMES/${name}.png"
  done
  ls -lh "$KEYFRAMES"/beat*.png
fi
