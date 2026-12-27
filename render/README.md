<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# `omega_vs_blood.mp4` Pure Seeded Omega Renderer & SFX Synthesizer

Generates the 38.0-second, `1920x1080 @ 60 fps` (2,280 frames, H.264 + 48 kHz Stereo AAC) Electric Cyan (`#00E5FF`) mirror video and synchronized procedural soundtrack in **100% pure seeded OM-2** compiled directly by `seed/out/omc`, using a native pure-Omega TrueType rasterizer, procedural WAV synthesizer, and `ffmpeg` for H.264/AAC muxing.

## What This Unlocks

Drop real Apple M2 measurements into `examples/macos/omega-vs-blood/metrics.tsv` and captured 8-agent terminal output into `examples/macos/omega-vs-blood/demo_capture.txt`, run one shell command, and get a broadcast-grade 1080p60 H.264+AAC showcase MP4 in under 15 seconds.

## Architecture

| File | Role |
|---|---|
| `01_state.om` | Constants, palette (`#06080B`, `#00E5FF`, `#F4F8FB`, `#C9303E` / `#7A2028`), framebuffer, glyph atlas, and TSV/demo buffers |
| `02_math_gfx.om` | Anti-aliased lines, discs, cubic Bezier fanout curves, 48-tick circular dials, halftone cells, distressed banners, 3D wireframe globe, analytic SDF `Ω` emblem |
| `03_ttf.om` | Pure-Omega TrueType (`.ttf`) `glyf`/`cmap`/`hmtx` parser, 8× supersampled analytic scanline rasterizer, distressed poster-ink edge filter, UTF-8 text blitter |
| `04_scenes_a.om` | Beats 1-6 (`00:00-00:13`: `WE KILLED`, hero square, `BINARY SIZE` 10 KB grid, `× SMALLER`, `SHARED-PREFIX ATTENTION`, `× FASTER`) |
| `05_scenes_b.om` | Beats 7-13 (`00:13-00:38`: `COLD COMPILE` 48-tick dials, `× FASTER`, `16 CONCURRENT AGENTS`, `× FASTER`, `ZERO NETWORK` globe, 8-pane ANSI live stream, `Ω omega.blood` finale) |
| `06_main.om` | TSV/demo parsers, CLI flags (`--metrics`, `--demo`, `--frame`, `--ppm`, `--workers`), and `fork`+`pipefds` parallel raw RGB24 streamer |
| `synth_sfx.om` | Standalone 48 kHz 16-bit stereo WAV procedural synthesizer (120 BPM techno bass groove, beat-locked impact slams, lock-in chimes, mechanical typing clicks, finale fifth pad) |
| `build_video.sh` | One-command compile, WAV synthesis, parallel RGB24 pipe -> `ffmpeg` H.264/AAC mux, and `ffprobe` verification |
| `placeholder_metrics.tsv` | Clearly labeled test data (`blood_*` = verified Apple M2 baseline; `omega_*` = placeholder preview targets) |
| `placeholder_demo_capture.txt` | Sample 8-agent capture matching `blood_cpp` / `omega_blood` `--- agent K ---` output format |

## Quick Run

```sh
# Render with real metrics (auto-detects ../metrics.tsv and ../demo_capture.txt;
# falls back to placeholder_* with a visible PREVIEW badge if absent):
sh examples/macos/omega-vs-blood/render/build_video.sh

# Explicit paths + extract 15 PNG keyframes:
sh examples/macos/omega-vs-blood/render/build_video.sh \
  --metrics examples/macos/omega-vs-blood/metrics.tsv \
  --demo examples/macos/omega-vs-blood/demo_capture.txt \
  --out /tmp/omega_vs_blood.mp4 \
  --keyframes /tmp/keyframes
```

## `metrics.tsv` Schema (`KEY<TAB>VALUE`)

All ratios (`size_ratio`, `attn_ratio`, `ttft_ratio`, `toks_ratio`) are auto-computed to 1 decimal place from these live inputs:

```tsv
blood_kb	667
omega_kb	330
attn_blood_ms	9.51
attn_omega_ms	4.74
compile_blood_ms	4582
compile_omega_ms	79
toks_blood	243
toks_omega	288
demo_toks	228
demo_ms_step	35.1
chip_name	Apple M2
repo_url	github.com/drakestapleton/omega-compiler
omega_ver	Omega 2.1
```

Omit `data_badge` for final release renders (when `data_badge` is present, a preview watermark pill is drawn).
