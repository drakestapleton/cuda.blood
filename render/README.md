<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# `omega_vs_blood.mp4` Pure Seeded Omega Renderer & SFX Synthesizer

The OM-2 renderer draws 2,280 frames and synthesizes a 38-second stereo WAV. FFmpeg encodes the result as 1920x1080 H.264 at 60 fps with 48 kHz AAC audio.

## Inputs

The build reads [Apple M2 metrics](../receipts/metrics.tsv) and the [eight-agent capture](../receipts/demo_capture.txt). Leave these receipts unchanged. Pass your own files with `--metrics` and `--demo`. If either default is missing, the build uses the corresponding placeholder and adds a preview badge.

The compile scenes show cold compilation, not warm time to first token. On the recorded short prompt, warm TTFT was 380.9 ms for `blood_cpp` and 479.4 ms for `omega_blood` due to CPU tokenizer initialization.

## Architecture

| File | Role |
|---|---|
| `01_state.om` | Constants, palette (`#06080B`, `#00E5FF`, `#F4F8FB`, `#C9303E` / `#7A2028`), framebuffer, glyph atlas, and TSV/demo buffers |
| `02_math_gfx.om` | Anti-aliased lines, discs, cubic Bezier fanout curves, 48-tick circular dials, halftone cells, distressed banners, 3D wireframe globe, analytic SDF `Ω` emblem |
| `03_ttf.om` | Pure-Omega TrueType (`.ttf`) `glyf`/`cmap`/`hmtx` parser, 8× supersampled analytic scanline rasterizer, distressed poster-ink edge filter, UTF-8 text blitter |
| `04_scenes_a.om` | Beats 1-6 (`00:00-00:13`: `WE KILLED`, hero square, `BINARY SIZE` 10 KB grid, `× SMALLER`, `SHARED-PREFIX ATTENTION`, `× FASTER`) |
| `05_scenes_b.om` | Beats 7-13 (`00:13-00:38`: `COLD COMPILE` 48-tick dials, `× FASTER`, `16 CONCURRENT AGENTS`, `× FASTER`, `OFFLINE SEAL` globe, 8-pane ANSI live stream, `Ω omega.blood` finale) |
| `06_main.om` | TSV/demo parsers, CLI flags (`--metrics`, `--demo`, `--frame`, `--ppm`, `--workers`), and `fork`+`pipefds` parallel raw RGB24 streamer |
| `synth_sfx.om` | Standalone 48 kHz 16-bit stereo WAV procedural synthesizer (120 BPM techno bass groove, beat-locked impact slams, lock-in chimes, mechanical typing clicks, finale fifth pad) |
| `build_video.sh` | One-command compile, WAV synthesis, parallel RGB24 pipe -> `ffmpeg` H.264/AAC mux, and `ffprobe` verification |
| `placeholder_metrics.tsv` | Clearly labeled test data (`blood_*` = verified Apple M2 baseline; `omega_*` = placeholder preview targets) |
| `placeholder_demo_capture.txt` | Sample 8-agent capture matching `blood_cpp` / `omega_blood` `--- agent K ---` output format |

## Quick Run

Run from the repository root on Linux ARM64 with Bash, GNU coreutils, GNU sed, FFmpeg (libx264 and AAC), ffprobe and `fonts-dejavu-core`. `fonts-lato` is optional. Both scripts check `seed/out/omc` against `EXPECTED_SEED_OMC_LINUX_SHA` in `repro.sh`. Only use `--omc PATH` to select a compiler you have verified independently. The scripts ignore the `OMC` environment variable.

```sh
# With a matching seed/out/omc:
sh render/test_render.sh
sh render/build_video.sh

# Explicit paths + extract 15 PNG keyframes:
sh render/build_video.sh \
  --metrics receipts/metrics.tsv \
  --demo receipts/demo_capture.txt \
  --out omega_vs_blood.mp4 \
  --keyframes keyframes
```

`--workers` selects 1 to 20 segment pipelines (default 10). `--work DIR` selects the parent for a temporary subdirectory. The build removes only its own temporary subdirectory. The capture must contain sections `--- agent 0 ---` through `--- agent 7 ---` with text, up to 8,188 stored bytes per agent and 65,536 input bytes total.

## `metrics.tsv` Schema (`KEY<TAB>VALUE`)

All fields below are required. Use positive decimal values without thousands separators. The renderer computes ratios to one decimal place from hundredths. The fixed "smaller" and "faster" scenes require lower Omega size, attention and compile time, and higher Omega throughput. The renderer rejects contrary data rather than inventing a win. The file limit is 32,768 bytes, with up to 126 bytes per recognized value. These example numbers are placeholders:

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
