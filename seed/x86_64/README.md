<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# `seed/x86_64/`: Native x86-64 Seed-Chain Bootstrap Ladder

> **Source-only bundle note:** Prebuilt `.bin` files are intentionally omitted from this repository. Run `sh seed/omega-from-seed.sh` on native x86-64 Linux (or `sh seed/omega-from-seed.sh --arch x86_64` with `qemu-x86_64`) to cold-bootstrap every rung from the 328-byte [`seed0_x86_64.hex`](seed0_x86_64.hex) source file.

Rebuilds Omega natively on x86-64 Linux from [`seed0_x86_64.hex`](seed0_x86_64.hex) through Rungs 0-5 and Rung-6 `seed/out/omc-x86_64`. Only `seed/rung0/load0.sh` (POSIX `printf`) sits outside the chain:

```text
seed0_x86_64.hex --load0.sh (POSIX printf)--> seed0_x86_64 (328 B, PF_R|PF_X)
  --> hex1_x86_64 (888 B, W^X)
  --> asm2_x86_64 (2,134 B, W^X)
  --> om4_x86_64 (15,950 B, W^X)
  --> omc stage1 (1,636,242 B, built by om4_x86_64 from seed/omc/omc.om)
  --> omc stage2 (1,798,618 B, target x86linux + seed/omc/omc.om)
  --> omc stage3 (1,798,618 B, byte-exact self-host fixpoint: stage2 == stage3)
  --> omc_uni (Rung-6 unified seed/out/omc-x86_64, stage2 == stage3)
```

Every rung is a static little-endian `ET_EXEC` `EM_X86_64` (`62`) ELF64 binary with strict `W^X` segments (`PT_LOAD` `PF_R|PF_X=5` for code/read-only data and `PF_R|PF_W=6` zero-fill BSS for tables/buffers; `seed0_x86_64` uses a single `PF_R|PF_X=5` segment and stack scratch only).

## Files

| File | Role | Bytes |
| :--- | :--- | ---: |
| `hex1_x86_64.hex` | Rung-1 source in `seed0_x86_64` 8-hex-digit word format | - |
| `hex1_x86_64.hex1` | Rung-1 byte-pair source for `hex1_x86_64` self-reproduction | - |
| `hex1_x86_64.bin` | Built Rung-1 hex-pair & single-char label loader (`:c`, `%c` rel32, `&c` abs32) | 888 |
| `asm2_x86_64.hex1` | Rung-2 source in `hex1_x86_64` byte-pair format | - |
| `asm2_x86_64.bin` | Built Rung-2 symbolic assembler (`:NAME`, `= NAME XX...`, `.b`/`.w`/`.q`/`.z`/`.s`, `%NAME`, `&NAME`) | 2,134 |
| `table_x86_64.s2` | Intel SDM Vol. 2 opcode byte definitions read before `om4_x86_64.s` | - |
| `om4_x86_64.s` | Rung-4 Omegese compiler source in `asm2_x86_64` syntax (`p_filesz` / `p_memsz` self-sized) | - |
| `om4_x86_64.bin` | Built Rung-4 native x86-64 compiler (`global *`, `enlarge`, `envcnt`/`envread`, `new`, `bound`, `long`/`int`, `read`/`write`/`exit`, traps `101`-`107`) | 15,950 |

The unified compiler includes fixes for silent loss of Blood code past fixed limits and incorrect signed arithmetic. The published Omega 2.1 binaries predate those fixes. The bootstrap prints the size and SHA-256 of the resulting compiler. A QEMU run checks emulation only, not native x86-64 execution.

The seed build also fixes a CUDA scheduling bug in the published compiler. Missing waits between GPU instructions could produce wrong results on the NVIDIA GB10 (`sm121`). The compiler now checks the final instructions of each CUDA kernel and refuses an unsafe schedule with exit code 61. Testing on one GB10 covered signed and unsigned 32-bit integer vector addition and multiplication, and FP32 fused multiply-add (`1.5 * a[i] + b[i]`), at lengths 1, 65, 4079 and 4096 and at up to 16,777,216 elements in one launch.
