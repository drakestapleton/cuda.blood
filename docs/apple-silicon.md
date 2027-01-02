# omega.blood: Unmodified `blood.cpp` Compiled by Omega 2.1 on Apple Silicon

The Apple Silicon study from this repository. [Back to the front page](../README.md): LLM serving on NVIDIA GPUs.

![omega.blood vs blood.cpp Apple Silicon M2 highlight montage](../media/omega-blood-hero.gif)

Compile the **exact, byte-for-byte unmodified** 22 `.blood` source files from [`Heman10x-NGU/blood.cpp`](https://github.com/Heman10x-NGU/blood.cpp) (commit `b725c792`, **0 lines changed**) directly into a self-signed 330,432 B Apple Silicon ARM64 Mach-O binary (`omega_blood`) using **Omega 2.1** (`omc --mode blood`): a standalone seeded compiler binary with an embedded pure-Omega Metal bridge linked directly to `/usr/lib/libSystem.B.dylib` (`1` dylib, `0` undefined symbols).

The Metal shaders in [kernels/](../kernels/) are Omega's tuned versions of upstream's (MIT, Copyright (c) 2026 Hemant), so the GPU speed rows compare the tuned shaders with the originals.

https://github.com/user-attachments/assets/85346ac3-1e65-48d1-91e8-436544eb6b25

- **38-second 1080p60 showcase video (rendered natively by pure-Omega [render/](../render/)):** above, from `media/omega_vs_blood.mp4` (`7.0 MiB`)
- **Full verified receipts (physical Apple M2, 8 GB RAM, macOS 26.6.2):** [receipts/run.txt](../receipts/run.txt), [receipts/results.json](../receipts/results.json), [receipts/metrics.tsv](../receipts/metrics.tsv), [receipts/baseline.json](../receipts/baseline.json), [receipts/demo_capture.txt](../receipts/demo_capture.txt)
- **Agent runbook:** [AGENTS.md](../AGENTS.md)

---

## Reproduce on Your Own Machine (One POSIX Shell Command)

Runs directly under macOS default `zsh` or `/bin/sh` (and Linux `aarch64` for cross-compile verification) using the standalone Omega 2.1 compiler binary (`omc`) and standard OS tools.

```sh
git clone https://github.com/drakestapleton/CUDA.blood && cd CUDA.blood

# 1. Verify all 22 unmodified blood.cpp source hashes, compile omega_blood natively,
#    verify exact 330,432 B Mach-O SHA-256 + 0 network symbols, and run Metal selfcheck (~5 seconds):
./repro.sh

# 2. Run the full Apple Silicon Llama-3.2-3B Q4_0 benchmark (8 & 16 concurrent agents + bit-exact parity):
./repro.sh --bench --download-model
```

*Already have `Llama-3.2-3B-Instruct-Q4_0.gguf` locally? Pass `--model /path/to/l32-3b-q4_0.gguf`. If `blood` (`0.0.22`) is also installed on your Mac, `./repro.sh --bench` automatically builds `blood_cpp` and verifies bit-exact token-for-token parity side by side.*

### Cold Bootstrap From the 408-Byte Seed (Optional)

Every line of the Omega 2.1 compiler, including the Blood `0.0.22` frontend ([seed/omc/uni/uni_blood.om](../seed/omc/uni/uni_blood.om)) and pure-Omega macOS Metal bridge ([seed/uncol/blood_metal_macos.om](../seed/uncol/blood_metal_macos.om)), is included as plain text under [seed/](../seed/). On Linux `aarch64` or `x86_64` (or a Linux container on Mac), you can ignore the GitHub Release binary and cold-bootstrap `omc-macos` from the 408-byte / 328-byte hex seed yourself:

```sh
sh seed/omega-from-seed.sh --cross-macos
# Produces bit-exact seed/out/omc-macos (SHA-256: 45650adbf0f81c2b1c3b28a7130e57d1db5382ba46a2acaf2d15e698e6bdf364)
```

---

## Physical Apple M2 Head-to-Head Results (`Verified on 2026-12-27` UTC)

Measured on a fanless **MacBook Air M2** (`Mac14,2`, 8-core CPU, 10-core GPU, 8 GB unified RAM, macOS 26.6.2) running `Llama-3.2-3B-Instruct-Q4_0.gguf` (`1.92 GB`, SHA-256 `4d491003...`) in alternating A/B rounds with thermal cooldowns.

| Metric | `omega_blood` (Omega 2.1) | `blood_cpp` (`blood 0.0.22 + clang`) | Ratio / Parity |
| --- | ---: | ---: | --- |
| **Binary size (`arm64` Mach-O)** | **330,432 B (`330 KB`)** | 667,030 B (`667 KB`) | **2.02x smaller** (`1` dylib, `0` `nm -u` symbols) |
| **Cold compile (same M2 CPU, 22 `.blood` files)** | **68.1 ms** (3x med) | 2,701.9 ms (warm: 156.0 ms) | **39.7x faster** (`2.29x` faster than blood warm) |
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
  - `nm -u omega_blood`: `0` undefined symbols (`0` network symbols, vs `75` on `blood_cpp`)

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
