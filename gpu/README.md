<!-- SPDX-License-Identifier: MIT -->
# GPU programs and a GPU library in Blood

The Blood programs exercise double precision and integer GPU operations. Omega programs supply CPU references. The guarded examples check generated code only.

| Part | What it is |
|---|---|
| [grid](grid/kernels.blood) | The first example: three field kernels, and three reductions from the library |
| [bloodgpu](primitives/README.md) | Library: sum, minimum, maximum, dot product, positions of extremes, prefix sums, histogram |
| [atomics](atomics/README.md) | Atomic operations for `u32`, `u64` and `f64` in GPU memory |
| [euler](euler/README.md) | 3D gas flow solver, checked against the exact Sod shock tube |
| [bench](bench/README.md) | Timing against CUDA C++ |

### What one thread does

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="../media/visuals/stencil-light.webp"><source media="(prefers-color-scheme: dark)" srcset="../media/visuals/stencil.webp"><img src="../media/visuals/stencil.webp" width="100%" alt="Left: one ball reads its six neighbors in three pairs, red across, blue down, green deep. Right: two hot spots on a field of beads melt and spread as every bead follows that rule."></picture></p>

This is `heat_step`, the kernel to read first. One thread owns one cell. It adds its neighbors in three pairs and moves a little toward them. The colors are the names in the code:

```blood
let across = src[i - 1] + src[i + 1]
let down = src[i - row] + src[i + row]
let deep = src[i - plane] + src[i + plane]
```

Start with the grid example. [kernels.blood](grid/kernels.blood) contains device code. [main.blood](grid/main.blood) uploads typed buffers, launches each kernel, synchronizes and downloads the results. Blood embeds the cubin in the host executable. [oracle.om](oracle.om) independently computes the expected bytes on the CPU.

These programs use the Blood compiler from [PR 11844](https://github.com/anomalyco/blood/pull/11844) with the patches below. The LLM server in the top-level guide has Omega kernels. The Apple Silicon study uses Metal and `omc --mode blood`. Neither is required here.

## Try it

**To run a finished program** you need Linux, a matching NVIDIA GPU and its normal driver. Nothing else.

**To build or check these programs from source** use Linux, GNU Make, Clang with the NVPTX backend, NVIDIA's `ptxas` and `cuobjdump` on `PATH`, and a native Omega compiler for the CPU checks. Only `bench` compiles CUDA C++. `verify` also needs `nvcc`, Compute Sanitizer, `/usr/bin/time` and read access to the kernel journal. No model weights or network service is involved.

With just GNU Make, GNU coreutils, a POSIX shell, grep, sed and a native Omega compiler, run `make -C gpu oracle-check OMC="$OMC"` to exercise CPU fixtures and negative controls. This does not test the GPU.

Omega is taking over that build step. Its Blood kernel compiler (`gpu/blood` in `https://omegese.com/git/omega-mv.git`) already compiles the three kernels in [kernels.blood](grid/kernels.blood) for the GB10 without Clang or NVIDIA's build tools, and the results match the CPU reference bit for bit. The Makefile here does not use it yet. The other kernels, and the H100, still need the tools above.

From the repository root, with the patched compiler and its matching `std-store` already built, run the following for an H100 target. Use absolute tool paths. The first command works without a GPU.

```sh
make -C gpu check ARCH=sm_90a BLOOD="$BLOOD" OMC="$OMC"
make -C gpu test  ARCH=sm_90a BLOOD="$BLOOD" OMC="$OMC"
```

`make -C gpu build` builds the host executable, PTX, cubin and disassembly. Each command creates a new output directory under `gpu/build/`. Use `OUT` to choose a fresh directory. `check` inspects standalone and embedded PTX, disassembled machine code, reference fixtures and invalid inputs without opening a GPU. Cross-compiling for `sm_90a` checks H100 code generation only.

`test` includes `check` and compares both output modes byte for byte against the CPU reference. A driver error, launch failure or mismatch fails the run. The Compute Sanitizer targets repeat both batches with memory and leak checks (`memcheck`), shared-memory hazard detection (`racecheck`) or synchronization checks (`synccheck`). Run each target separately. Inspect the device log for new GPU faults during each run.

## Build the compiler for DGX Spark

`bootstrap` applies four patches to a separate Blood PR workspace at `324484f4`, in this order. They do not target the Omega compiler in `../seed/`. See the [upstream license](LICENSE.blood).

* [sm121.patch](sm121.patch): the PR stops at `sm_120a` for the 12.x family. This adds a distinct architecture bit, compiler detection and runtime image selection for compute capability 12.1. The codec tests move their invalid-bit control to the next unused bit.
* [atomics.patch](atomics.patch): the [atomic operations](atomics/README.md). The library needs them.
* [lookup.patch](lookup.patch): a program that uses a library holds one GPU image per package. The runtime tried them in turn, and each wrong guess was a failed driver call. It now asks the image that lists the kernel first.
* [branch.patch](branch.patch): keeps an `f64` division inside the `if` that guards it. Clang computed the division in every thread and then selected the result. The patch passes Clang three LLVM options for GPU code. They do not cover a guarded square root, which LLVM prices as a cheap instruction. `make -C gpu guarded-check` compiles [three small kernels](guarded/kernels.blood) and fails if a branch is lost. See the [effect on speed](bench/README.md#effect-of-branchpatch).

Set `ARCHIVE` to the local [PR source archive](https://codeload.github.com/anomalyco/blood/tar.gz/324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f), `SEED` to the extracted `blood` executable from the [official 0.0.26 release](https://github.com/anomalyco/blood/releases/tag/v0.0.26), and `OMC` to a verified native Omega compiler. Check the archive against the release checksums before extraction. `bootstrap` checks the executable itself against these SHA-256 values before running it:

| Linux host | Release archive | SHA-256 of `blood` |
|---|---|---|
| aarch64 | `blood-0.0.26-linux-arm64.tar.gz` | `8d0df82d3051b200ef1c2b041ec62920c60455dab84893e99ebab2fb51ef47a0` |
| x86_64 | `blood-0.0.26-linux-x86_64.tar.gz` | `f6f1c44da629d35f7fc79dfb3fe16bbc4ed8aaeaba0877659229b579e2413f40` |

These commands assume Clang 18 and CUDA Toolkit 13.0 on Linux ARM64.

```sh
export BLOOD_CC="$(command -v clang-18)"
export BLOOD_PTXAS="$(command -v ptxas)"
make -C gpu bootstrap ARCHIVE="$ARCHIVE" SEED="$SEED"
make -C gpu -j5 verify OMC="$OMC"
```

`verify` runs the compiler tests and every check of every part: results against the references, the controls that must fail, the three Compute Sanitizer tools, H100 code generation and the 256 cubed solver run. It prints one line per part and fails if any part fails or the kernel log shows a new GPU fault (Xid), including one caused by another program. It does not take timings. Each part also has its own targets, described in its guide.

The bootstrap verifies the archive digest, extracts only the compiler workspace into a new `gpu/build/toolchain/`, applies the patches there and builds a private compiler and standard library. It leaves existing checkouts and installed tools alone. For a second build, pass a fresh `TOOLCHAIN` directory to each command.

By default the Makefile requests PTX 8.3. With `BLOOD_PTX=83` and `ARCH=sm_121`, the patch asks Clang for portable `sm_90` PTX because Clang 18 does not recognize `sm_121`. NVIDIA's assembler still targets `sm_121`. The cubin, cache key and device lookup all use the physical target. Avoid architecture-specific inline PTX in this mode. Other PTX versions keep the original Clang target and require a compatible Clang and assembler.

## What the grid test covers

The [H100 experiments linked from the PR](https://github.com/jjjrmy/suppressor-sim/tree/d4cf34400c1af4e936ff2c179a4e206f8f9bec39/blood-gpu-test) motivated these examples. The default mode runs three field kernels on `std.gpu.Ptr<f64>`.

* `daxpy` computes `scale * x + y`. With `delta = 2^-30`, the first output must preserve `delta` and the second must round to zero. The latter distinguishes a separate multiply and add from a fused operation.
* `heat_step` updates the interior of a 3D grid with a seven-point stencil. X varies fastest. The six faces retain their initial destination values.
* `limit_slopes` calls a Blood `@device` helper for the conditional division from an Euler solver. This tests the values of the expression alone. `make guarded-check` tests that the compiler keeps the branch.

The cases exercise a 37 x 13 x 9 grid with partial blocks on all axes, a 16 x 4 x 4 grid with exact block coverage and a 2 x 1 x 1 grid without an interior. The last case runs again with the scale rounded through `f32` to check that the comparison detects lost precision. The driver keeps one context for the batch, checks a guard element after each kernel and reports the device and launch names to standard error.

### Reductions

The reductions are functions of the [bloodgpu](bloodgpu) library. With `--reduce`, each block reads up to 256 consecutive elements into shared memory. Each thread starts with X for `reduce_sum` and `reduce_max`, or the separately rounded product of X and Y for `dot_product`. At strides 128, 64, 32, 16, 8, 4, 2 and 1, all threads synchronize before the lower lanes combine their values with valid partners. Missing lanes stay out of the arithmetic. Equal maxima keep the left value and a NaN propagates. A sum or dot product that is NaN is always `0x7ff8000000000000`.

Thread zero writes one partial per block. The next launch reduces the partials in a separate device buffer, using `reduce_sum` for the remaining dot product passes. Only the final scalars return to the host. The Omega reference uses the same order because changing the grouping of floating-point additions can change the result.

Cases 5 and 6 compare a single negative double with its rounded-through-`f32` counterpart. All three results must differ. Case 7 checks product rounding before cancellation. Case 8 places a cancelling pair 128 positions apart in a full block. Case 9 has 257 negative elements with the largest in the tail. Case A needs three passes for 65,537 elements. Case B checks the sign of negative zero.

## Run your own data

Run `./grid first.bin second.bin > results.bin` from the build output directory. Each input file starts with little-endian `u32` values `nx, ny, nz, n`, followed by `f64` values `scale, rate`, then two arrays of `n` doubles, X and Y. Dimensions must be positive, `nx * ny * nz` must equal `n`, and the grid must fit the device's launch and memory limits.

By default the program writes three consecutive arrays of `n` little-endian doubles per file in launch order. Each calculation starts from the original X and Y.

Run `./grid --reduce first.bin second.bin > results.bin` to use the same input format and write exactly 24 bytes per file. The three little-endian doubles are the sum of X, the maximum of X and the dot product of X and Y, in that order. This mode ignores `scale` and `rate`. To replay the three-pass fixture from a test output directory, run `./grid --reduce A.in > replay.bin && cmp A.ref replay.bin`.

In either mode, check the exit status before consuming results, since a later file can fail after earlier outputs were written.
