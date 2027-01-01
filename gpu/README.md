<!-- SPDX-License-Identifier: MIT -->
# Write and launch GPU kernels in Blood

[kernels.blood](grid/kernels.blood) contains the device code. [main.blood](grid/main.blood) uploads typed buffers, launches each kernel, synchronizes and downloads the results. Blood embeds the cubin in the host executable. [oracle.om](oracle.om) independently computes the expected bytes on the CPU.

This example uses the Blood compiler from [PR 11844](https://github.com/anomalyco/blood/pull/11844). The LLM server in the top-level guide has Omega kernels. The Apple Silicon study uses Metal and `omc --mode blood`. Neither is required to run this example.

## Try it

Use Linux, GNU Make, Clang with the NVPTX backend, CUDA Toolkit tools (`ptxas`, `cuobjdump`) and a native Omega compiler for the CPU checks. The run targets also need a matching NVIDIA device and the CUDA driver. No CUDA C++ compilation, model weights or network service is involved.

From the repository root, with a PR compiler and its matching `std-store` already built, run the following for an H100 target. Use absolute tool paths. The first command works without a GPU.

```sh
make -C gpu check ARCH=sm_90a BLOOD="$BLOOD" OMC="$OMC"
make -C gpu test  ARCH=sm_90a BLOOD="$BLOOD" OMC="$OMC"
```

`make -C gpu build` builds the host executable, PTX, cubin and disassembly. Each command creates a new output directory under `gpu/build/`. Use `OUT` to choose a fresh directory. `check` inspects standalone and embedded PTX, disassembled machine code, reference fixtures and invalid inputs without opening a GPU. Cross-compiling for `sm_90a` checks H100 code generation only.

`test` includes `check` and compares both output modes byte for byte against the CPU reference. A driver error, launch failure or mismatch fails the run. The Compute Sanitizer targets repeat both batches with memory and leak checks (`memcheck`), shared-memory hazard detection (`racecheck`) or synchronization checks (`synccheck`). Run each target separately. Inspect the device log for new GPU faults during each run.

## Build the compiler for DGX Spark

The PR at `324484f4` stops at `sm_120a` for the 12.x family. [sm121.patch](sm121.patch) adds a distinct architecture bit, compiler detection and runtime image selection for compute capability 12.1. The codec tests move their invalid-bit control to the next unused bit. See the [upstream license](LICENSE.blood).

Set `ARCHIVE` to the local [PR source archive](https://codeload.github.com/anomalyco/blood/tar.gz/324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f), `SEED` to an existing Blood 0.0.26 executable for your host, and `OMC` to a verified native Omega compiler. These commands assume Clang 18 and CUDA Toolkit 13.0 on Linux ARM64.

```sh
export BLOOD_CC="$(command -v clang-18)"
export BLOOD_PTXAS="$(command -v ptxas)"
make -C gpu bootstrap ARCHIVE="$ARCHIVE" SEED="$SEED"
make -C gpu compiler-test
make -C gpu test OMC="$OMC"
make -C gpu memcheck OMC="$OMC"
make -C gpu racecheck OMC="$OMC"
make -C gpu synccheck OMC="$OMC"
```

The bootstrap verifies the archive digest, extracts only the compiler workspace into a new `gpu/build/toolchain/`, applies the patch there and builds a private compiler and standard library. It leaves existing checkouts and installed tools alone. For a second build, pass a fresh `TOOLCHAIN` directory to each command.

By default the Makefile requests PTX 8.3. With `BLOOD_PTX=83` and `ARCH=sm_121`, the patch asks Clang for portable `sm_90` PTX because Clang 18 does not recognize `sm_121`. NVIDIA's assembler still targets `sm_121`. The cubin, cache key and device lookup all use the physical target. Avoid architecture-specific inline PTX in this mode. Other PTX versions keep the original Clang target and require a compatible Clang and assembler.

## What the test covers

The [H100 experiments linked from the PR](https://github.com/jjjrmy/suppressor-sim/tree/d4cf34400c1af4e936ff2c179a4e206f8f9bec39/blood-gpu-test) motivated these examples. The default mode runs three field kernels on `std.gpu.Ptr<f64>`.

* `daxpy` computes `scale * x + y`. With `delta = 2^-30`, the first output must preserve `delta` and the second must round to zero. The latter distinguishes a separate multiply and add from a fused operation.
* `heat_step` updates the interior of a 3D grid with a seven-point stencil. X varies fastest. The six faces retain their initial destination values.
* `limit_slopes` calls a Blood `@device` helper for the conditional division from the Euler example. This tests the expression alone. It makes no guarantee that the GPU skips division or that an entire Euler solver matches CUDA C++.

The cases exercise a 37 x 13 x 9 grid with partial blocks on all axes, a 16 x 4 x 4 grid with exact block coverage and a 2 x 1 x 1 grid without an interior. The last case runs again with the scale rounded through `f32` to check that the comparison detects lost precision. The driver keeps one context for the batch, checks a guard element after each kernel and reports the device and launch names to standard error.

### Reductions

With `--reduce`, each block reads up to 256 consecutive elements into shared memory. Each thread starts with X for `reduce_sum` and `reduce_max`, or the separately rounded product of X and Y for `dot_product`. At strides 128, 64, 32, 16, 8, 4, 2 and 1, all threads synchronize before the lower lanes combine their values with valid partners. Missing lanes stay out of the arithmetic. Equal maxima keep the left value and a NaN propagates.

Thread zero writes one partial per block. The next launch reduces the partials in a separate device buffer, using `reduce_sum` for the remaining dot product passes. Only the final scalars return to the host. The Omega reference uses the same order because changing the grouping of floating-point additions can change the result.

Cases 5 and 6 compare a single negative double with its rounded-through-`f32` counterpart. All three results must differ. Case 7 checks product rounding before cancellation. Case 8 places a cancelling pair 128 positions apart in a full block. Case 9 has 257 negative elements with the largest in the tail. Case A needs three passes for 65,537 elements. Case B checks the sign of negative zero.

## Run your own data

Run `./grid first.bin second.bin > results.bin` from the build output directory. Each input file starts with little-endian `u32` values `nx, ny, nz, n`, followed by `f64` values `scale, rate`, then two arrays of `n` doubles, X and Y. Dimensions must be positive, `nx * ny * nz` must equal `n`, and the grid must fit the device's launch and memory limits.

By default the program writes three consecutive arrays of `n` little-endian doubles per file in launch order. Each calculation starts from the original X and Y.

Run `./grid --reduce first.bin second.bin > results.bin` to use the same input format and write exactly 24 bytes per file. The three little-endian doubles are the sum of X, the maximum of X and the dot product of X and Y, in that order. This mode ignores `scale` and `rate`. To replay the three-pass fixture from a test output directory, run `./grid --reduce A.in > replay.bin && cmp A.ref replay.bin`.

In either mode, check the exit status before consuming results, since a later file can fail after earlier outputs were written.
