<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# AGENTS.md: Running and Auditing `omega.blood`

This repository reproduces the exact drop-in compiler swap of Omega 2.1 (`omc --mode blood`) on the 22 unmodified `.blood` source files from `Heman10x-NGU/blood.cpp` (`b725c792`).

## 1. Quick Verification (Compile and Self-Check, ~5 Seconds)

Works on Apple Silicon macOS (`Darwin arm64`, default `zsh` or `/bin/sh`) and Linux `aarch64` (cross-compile verification):

```sh
./repro.sh
```

What `./repro.sh` verifies:
1. Resolves local `seed/out/omc*` or fetches the SHA-256-verified Omega 2.1 (`--mode blood`) compiler from this repo's `v2.1.0` GitHub Release (falling back to Hugging Face).
2. Clones `Heman10x-NGU/blood.cpp` at exact commit `b725c792a00561ce2406c39f865bef27572a77e1`.
3. Checks all 22 upstream `.blood` files against [UPSTREAM_SHA256.txt](UPSTREAM_SHA256.txt) (0 edits allowed).
4. Compiles `omega_blood` (`a64macos` Mach-O) and verifies exact size (`330,432` bytes) and SHA-256 (`62267f746e3a47a4a5b4a85faae059cc26faa99472dcc36723748225a68aeb93`).
5. On Apple Silicon macOS: verifies `otool -L` (`/usr/lib/libSystem.B.dylib` only), `nm -u` (`0` undefined symbols, `0` network symbols), and live Metal `./omega_blood selfcheck`.

## 2. Full Apple Silicon Llama-3.2-3B Q4_0 Benchmark & Parity Check

```sh
# Download Llama-3.2-3B-Instruct-Q4_0.gguf (~1.83 GiB) and benchmark 1 / 8 / 16 agents
./repro.sh --bench --download-model

# Or point at an existing GGUF file
./repro.sh --bench --model /path/to/l32-3b-q4_0.gguf
```

If `blood` (`0.0.22`) is installed (`PATH` or `~/.blood/bin/blood`), `./repro.sh --bench` automatically builds `blood_cpp` and verifies 100% bit-exact token parity on `generate`, 8 agents, and 16 agents.

## 3. Negative Control (Verify Tamper Detection)

Append 1 byte to a cloned `blood.cpp/src/main.blood` and pass `--blood-dir <dir>` to `./repro.sh`; the script MUST fail closed with `FAIL: SHA-256 mismatch on src/main.blood` and non-zero exit.

## 4. Cold Bootstrap From Source (Linux ARM64 / x86-64 or Container)

```sh
sha256sum -c SHA256SUMS.txt
sh seed/omega-from-seed.sh --cross-macos
```

## 5. Reporting Rules

- Never alter or overwrite files under [receipts/](receipts/) or [UPSTREAM_SHA256.txt](UPSTREAM_SHA256.txt).
- Always disclose the honest short-prompt warm TTFT trade-off (`blood_cpp` `380.9 ms` vs `omega_blood` `479.4 ms` due to CPU tokenizer init, while `omega_blood` leads on GPU prefill, GPU decode, shared-prefix attention, 8/16-agent decode, binary size, and cold compile).
- Keep all markdown free of em/en dashes and local private paths.
