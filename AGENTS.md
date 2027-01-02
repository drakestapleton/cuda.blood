<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# AGENTS.md: Running and Auditing CUDA.blood

The [NVIDIA serving example](README.md#serve-it) uses Omega 2.1.7 in `omega-mv`. This runbook covers the separate [Apple Silicon study](docs/apple-silicon.md), `omega.blood`, pinned to Omega 2.1 (`omc --mode blood`).

## 1. Quick Verification (Compile and Self-Check, ~5 Seconds)

Works on Apple Silicon macOS (`Darwin arm64`, default `zsh` or `/bin/sh`) and Linux `aarch64` (cross-compile verification):

```sh
./repro.sh
```

What `./repro.sh` verifies:
1. Checks `OMC`, `seed/out` or the local cache against either host pin in `repro.sh`. Only `--omc PATH` explicitly trusts another compiler; the output checks still apply. Without a local match, Linux builds from source if available and requires the seed pin. Downloads must match the published Omega 2.1 pin from [run.txt](receipts/run.txt). They use Hugging Face revision `93c8ee7417ef253a2903ebe244369336d16a995d` first. The GitHub `v2.1.0` fallback is not published yet.
2. Clones `Heman10x-NGU/blood.cpp` at exact commit `b725c792a00561ce2406c39f865bef27572a77e1` or checks an existing `--blood-dir` Git checkout.
3. Checks [UPSTREAM_SHA256.txt](UPSTREAM_SHA256.txt) and all 22 files: 18 from `blood.cpp` and 4 from `anomalyco/blood` `pkg/gguf` v0.0.22. The compiler takes the 18 plus `gguf.blood` and `gguf_kv.blood`; the other two are checked only.
4. Compiles `omega_blood` (`a64macos` Mach-O) and verifies exact size (`330,432` bytes) and SHA-256 (`62267f746e3a47a4a5b4a85faae059cc26faa99472dcc36723748225a68aeb93`).
5. On Apple Silicon macOS: verifies `otool -L` (`/usr/lib/libSystem.B.dylib` only), `nm -u` (`0` undefined symbols, `0` network symbols), and live Metal `./omega_blood selfcheck`.

## 2. Full Apple Silicon Llama-3.2-3B Q4_0 Benchmark & Parity Check

```sh
# Download Llama-3.2-3B-Instruct-Q4_0.gguf (~1.79 GiB) and benchmark 1 / 8 / 16 agents
./repro.sh --bench --download-model

# Or point at an existing GGUF file
./repro.sh --bench --model /path/to/l32-3b-q4_0.gguf
```

The benchmark requires Python 3 for JSON checks. Downloads and automatically selected files must match [baseline.json](receipts/baseline.json); an explicit `--model` allows a different digest with a warning. With `blood` on `PATH` or in `~/.blood/bin/blood`, it builds a fresh `blood_cpp` and compares tokens on `generate`, 8 agents and 16 agents. Use `blood` 0.0.22 to match the study. Without it, parity is `NOT_RUN`. This is not a replay of all nine historical controls.

## 3. Negative Control (Verify Tamper Detection)

Append 1 byte to a cloned `blood.cpp/src/main.blood` and pass `--blood-dir <dir>` to `./repro.sh`; the script MUST fail closed with `FAIL: SHA-256 mismatch on src/main.blood` and non-zero exit.

## 4. Cold Bootstrap From Source (Linux ARM64 / x86-64 or Container)

The published Omega 2.1 binaries predate fixes for silent loss of Blood code past fixed limits and incorrect signed arithmetic. The seed build includes both fixes. Compare the Linux ARM64 and macOS outputs with `EXPECTED_SEED_OMC_LINUX_SHA` and `EXPECTED_SEED_OMC_MACOS_SHA` in `repro.sh`, not the historical compiler hashes.

The seed build also fixes a CUDA scheduling bug in the published compiler. Missing waits between GPU instructions could produce wrong results on the NVIDIA GB10 (`sm121`). The compiler now checks the final instructions of each CUDA kernel and refuses an unsafe schedule with exit code 61. Testing on one GB10 covered signed and unsigned 32-bit integer vector addition and multiplication, and FP32 fused multiply-add (`1.5 * a[i] + b[i]`), at lengths 1, 65, 4079 and 4096 and at up to 16,777,216 elements in one launch.

```sh
sha256sum -c SHA256SUMS.txt
sh seed/omega-from-seed.sh --cross-macos
```

## 5. Reporting Rules

- Never alter or overwrite files under [receipts/](receipts/) or [UPSTREAM_SHA256.txt](UPSTREAM_SHA256.txt).
- Always disclose the honest short-prompt warm TTFT trade-off (`blood_cpp` `380.9 ms` vs `omega_blood` `479.4 ms` due to CPU tokenizer init, while `omega_blood` leads on GPU prefill, GPU decode, shared-prefix attention, 8/16-agent decode, binary size, and cold compile).
- Keep all markdown free of em/en dashes and local private paths.
