<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# omega.blood: Unmodified `blood.cpp` Compiled by Omega 2.1 on Apple Silicon

The Apple Silicon study from this repository. [Back to the front page](../README.md): LLM serving on NVIDIA GPUs.

![omega.blood vs blood.cpp Apple Silicon M2 highlight montage](../media/omega-blood-hero.gif)

Verify 18 unmodified `.blood` files from [`Heman10x-NGU/blood.cpp`](https://github.com/Heman10x-NGU/blood.cpp) (commit `b725c792`) and 4 from `anomalyco/blood` `pkg/gguf` v0.0.22. **Omega 2.1** (`omc --mode blood`) compiles the 18 plus `gguf.blood` and `gguf_kv.blood` into a signed 330,432 B Apple Silicon ARM64 Mach-O binary (`omega_blood`). Its pure-Omega Metal bridge links to `/usr/lib/libSystem.B.dylib` (`1` dylib, `0` undefined symbols).

The Metal shaders in [kernels/](../kernels/) are Omega's tuned versions of upstream's (MIT, Copyright (c) 2026 Hemant), so the GPU speed rows compare the tuned shaders with the originals.

- **38-second 1080p60 showcase video ([renderer](../render/)):** [media/omega_vs_blood.mp4](../media/omega_vs_blood.mp4) (`6,747,879 bytes`)
- **Full verified receipts (physical Apple M2, 8 GB RAM, macOS 26.6.2):** [receipts/run.txt](../receipts/run.txt), [receipts/results.json](../receipts/results.json), [receipts/metrics.tsv](../receipts/metrics.tsv), [receipts/baseline.json](../receipts/baseline.json), [receipts/demo_capture.txt](../receipts/demo_capture.txt)
- **Agent runbook:** [AGENTS.md](../AGENTS.md)

---

## Reproduce on Your Own Machine (One POSIX Shell Command)

Run from `zsh` or `/bin/sh` with Git, curl and `shasum` or `sha256sum`. On macOS install the Command Line Tools for `otool` and `nm`. Linux `aarch64` verifies the cross-compile only. For offline use, supply `--omc` and `--blood-dir` with the pinned compiler and Git checkout. Use `--out omega_blood` to keep the binary.

```sh
git clone https://github.com/drakestapleton/CUDA.blood && cd CUDA.blood

# 1. Verify 22 hashes and the 330,432 B Mach-O digest. On Mac also check linkage and Metal:
./repro.sh

# 2. Apple Silicon only, Python 3 required. Token parity also requires the blood compiler:
./repro.sh --bench --download-model
```

Already have the pinned `Llama-3.2-3B-Instruct-Q4_0.gguf`? Run `./repro.sh --bench --model /path/to/l32-3b-q4_0.gguf`. With `blood` installed (study version `0.0.22`), this builds `blood_cpp` and compares tokens side by side. Otherwise parity is `NOT_RUN`.

### Cold Bootstrap From the 408-Byte Seed (Optional)

The published Omega 2.1 binaries predate fixes for silent loss of Blood code past fixed limits and incorrect signed arithmetic. The [seed build](../seed/) includes both fixes. Both compilers must produce the same 330,432-byte study executable. `repro.sh` accepts either host pin locally or through `OMC`, but only the published pin for downloads and only the seed pin for a fresh bootstrap.

The seed build also fixes a CUDA scheduling bug in the published compiler. Missing waits between GPU instructions could produce wrong results on the NVIDIA GB10 (`sm121`). The compiler now checks the final instructions of each CUDA kernel and refuses an unsafe schedule with exit code 61. Testing on one GB10 covered signed and unsigned 32-bit integer vector addition and multiplication, and FP32 fused multiply-add (`1.5 * a[i] + b[i]`), at lengths 1, 65, 4079 and 4096 and at up to 16,777,216 elements in one launch.

Build the [Blood frontend](../seed/omc/uni/uni_blood.om) and [Metal bridge](../seed/uncol/blood_metal_macos.om) on Linux `aarch64` (408-byte seed) or `x86_64` (328-byte seed), including in a Linux container on Mac. Copy `seed/out/omc-macos` to the same location on the Mac before running `./repro.sh`.

```sh
sha256sum -c SHA256SUMS.txt && sh seed/omega-from-seed.sh --cross-macos
# Compare seed/out/omc-macos with EXPECTED_SEED_OMC_MACOS_SHA in repro.sh
sha256sum seed/out/omc-macos
```

---

## Physical Apple M2 Head-to-Head Results (`Verified on 2026-12-27` UTC)

Measured on a fanless **MacBook Air M2** (`Mac14,2`, 8-core CPU, 10-core GPU, 8 GB unified RAM, macOS 26.6.2) running `Llama-3.2-3B-Instruct-Q4_0.gguf` (`1.92 GB`, SHA-256 `4d491003...`) in alternating A/B rounds with thermal cooldowns.

| Metric | `omega_blood` (Omega 2.1) | `blood_cpp` (`blood 0.0.22 + clang`) | Ratio / Parity |
| --- | ---: | ---: | --- |
| **Binary size (`arm64` Mach-O)** | **330,432 B (`330 KB`)** | 667,030 B (`667 KB`) | **2.02x smaller** (`1` dylib, `0` `nm -u` symbols) |
| **Cold compile (same M2 CPU)** | **68.1 ms** (3x med) | 2,701.9 ms (warm: 156.0 ms) | **39.7x faster** (`2.29x` faster than blood warm) |
| **Shared-prefix attention (`8 agents x 3,072 KV x 28L`)** | **4.790 ms** (`73.5 GB/s`) | 9.490 ms (`37.1 GB/s`) | **1.98x faster** (`max_abs_err = 5.22e-8`) |
| **Shared-prefix attention (`16 agents x 3,072 KV x 28L`)** | **8.647 ms** (`40.7 GB/s`) | 14.806 ms (`23.8 GB/s`) | **1.71x faster** |
| **8 concurrent agents (`3,072` shared KV, `-n 64`)** | **227.71 tok/s** (`35.13 ms/step`) | 186.60 tok/s (`42.87 ms/step`) | **1.22x faster**, `512/512` tokens EXACT |
| **16 concurrent agents (`3,072` shared KV, `-n 64`)** | **287.99 tok/s** (peak `291.6`) | 235.46 tok/s (peak `243.4`) | **1.22x faster**, `1,024/1,024` tokens EXACT |
| **Live 8-agent `--demo` (`suffixes.json`, `-n 64`)** | **218.92 tok/s** (`36.54 ms/step`) | 182.58 tok/s (`43.82 ms/step`) | **1.20x faster**, `512/512` EXACT (`94` PTY frames) |
| **`selfcheck` (`Gpu.open` + Metal shader compile)** | **26.82 ms** (`5.28 MB`) | 30.59 ms (`5.62 MB`) | **1.14x faster**, PASS |
| **Parity & mutation controls** | **9/9 PASS** (`43/43` kernels, `192/192` greedy) | Reference | 1-token flip mutant **CAUGHT** |

### Honest Trade-Off Note (Short-Prompt Warm TTFT)

On a 2-token prompt (`generate -n 1 --ignore-eos` on `"Hello there"`, 5 alternating pairs):
- `omega_blood` beats `blood_cpp` on **GPU prefill** (`211.0` vs `216.3 ms`) and **GPU decode** (`25.4` vs `28.9 ms`).
- `blood_cpp`'s AOT CPU binary leads by `~105 ms` on one-time **CPU GGUF/tokenizer init** (`141.0` vs `246.3 ms`), giving total short-prompt warm TTFT of `380.9 ms` (`blood_cpp`) vs `479.4 ms` (`omega_blood`).
- Host-only CPU subcommands: `info` `66.1` vs `33.6 ms`, `tokenize_3072` `153.8` vs `46.3 ms` (both byte-exact).

---

## Frozen Digests and Binary Linkage Receipts

- **Upstream `Heman10x-NGU/blood.cpp`:** commit `b725c792a00561ce2406c39f865bef27572a77e1` (`0` edits; all 22 file hashes locked in [UPSTREAM_SHA256.txt](../UPSTREAM_SHA256.txt))
- **Emitted `omega_blood` (`a64macos` Mach-O, self-signed, cross-OS identical Spark == M2):**
  - Size: `330,432` bytes
  - SHA-256: `62267f746e3a47a4a5b4a85faae059cc26faa99472dcc36723748225a68aeb93`
  - `otool -L omega_blood`: `/usr/lib/libSystem.B.dylib` only (`1` dylib vs `4` on `blood_cpp`)
  - `nm -u omega_blood`: `0` undefined symbols vs `75` on `blood_cpp`. The receipt reports `0` network symbols for both.

## High-Resolution Stills (`1920x1080`)

[01 Hero](../media/photos/01-hero-slam.jpg) | [02 Binary Size](../media/photos/02-binary-size.jpg) | [03 Shared-Prefix Attn](../media/photos/03-shared-prefix-attn.jpg) | [04 Cold Compile](../media/photos/04-cold-compile-dials.jpg) | [05 16-Agent Race](../media/photos/05-agents-16-race.jpg) | [06 Offline Seal](../media/photos/06-zero-network.jpg) | [07 Live 8-Pane Demo](../media/photos/07-live-8pane-demo.jpg) | [08 Finale](../media/photos/08-finale-omega-blood.jpg)

## Repository Layout

Paths below are from the repository root.

- [repro.sh](../repro.sh): Strictly POSIX `/bin/sh` one-command reproducer & benchmark runner (works under `zsh` and `/bin/sh`)
- [UPSTREAM_SHA256.txt](../UPSTREAM_SHA256.txt) & [upstream_gguf/](../upstream_gguf/): Frozen 22-file upstream checksums and `pkg/gguf` `v0.0.22` sources
- [kernels/](../kernels/): 6 optimized Apple Silicon Metal shaders embedded by Omega 2.1's pure-Omega Metal bridge
- [seed/](../seed/): Full plain-text Omega 2.1 compiler source chain (408 B ARM64 / 328 B x86-64 seed through `uni_blood.om` and `blood_metal_macos.om`)
- [receipts/](../receipts/): Complete physical Apple M2 raw JSON runs, TSV metrics, and `run.txt`
- [render/](../render/) & [media/](../media/): Pure-Omega 1080p60 video renderer, 38s MP4, hero GIF, and 8 photographs

## License and Attribution

MIT License. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE). Upstream `blood.cpp` architecture and `.blood` sources by Hemant Kumar (`Heman10x-NGU/blood.cpp`), reproduced unmodified at `b725c792` strictly as the benchmark input.
