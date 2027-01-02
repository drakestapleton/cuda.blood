<!-- SPDX-License-Identifier: MIT -->
# bloodgpu: GPU array operations for Blood programs

[bloodgpu](../bloodgpu) is a local Blood package with reductions, extrema with their positions, prefix sums and a histogram over `std.gpu.Buf<f64>`. The program in this folder runs every operation and compares the bytes with [oracle.om](oracle.om), a CPU reference written in Omega from the rules below.

## Use it from your program

Both packages must be members of one workspace ([../workspace.blood](../workspace.blood)). In your `package.blood`:

```blood
deps: [Dep { name: "bloodgpu", allow_ffi: true }]
ffi: Ffi {}
```

The library needs a compiler that has `std.gpu.atomic_add_g_u64`.

```blood
let ws = bloodgpu.Workspace.new()
let total = bloodgpu.reduce_sum(d, mut ws, x)?
let top = bloodgpu.argmax(d, mut ws, x)?          // top.value, top.index
bloodgpu.inclusive_scan(d, mut ws, x, out)?       // out may be x
let missed = bloodgpu.histogram(d, mut ws, x, 0.0, 1.0, counts)?
ws.release(d)?
```

| Function | Result |
|---|---|
| `reduce_sum`, `reduce_max`, `reduce_min` | one `f64` |
| `dot_product` | sum of the rounded products |
| `argmin`, `argmax` | `Extremum { value: f64, index: u64 }` |
| `inclusive_scan`, `exclusive_scan` | `f64` prefix sums in your buffer |
| `histogram` | `u64` counts in your buffer, `counts.len` bins; returns `Outside { below, above, nan }` |

Each call returns after the GPU has finished. A `Workspace` keeps the temporary device buffers and allocates again only when a call needs more. `ws.allocations()` counts allocations since creation and `ws.bytes()` reports current holdings. Invalid arguments leave the buffers intact. A failure during computation attempts to release them before returning the original `std.gpu.Error`. Release on the same device that owns the buffers.

These are refused with `InvalidArg` before anything is launched: a zero length, a length over `MAX_LEN` (0xffffff00, because kernels index with `u32`), a null buffer, different lengths, a scan output that partly overlaps its input, zero bins, bounds that are not finite with `lo < hi`, a range wider than `f64`, counts over the input and a Workspace holding another device's buffers.

## Exact results

Floating point addition depends on grouping, so the grouping is part of the result.

**Reductions.** Blocks of 256 consecutive elements are reduced by a tree: at distances 128, 64, 32, 16, 8, 4, 2 and 1, lane `t` combines with lane `t + distance`. The block results are reduced the same way until one is left. No fused multiply-add is used.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="../../media/visuals/fold-light.webp"><source media="(prefers-color-scheme: dark)" srcset="../../media/visuals/fold.webp"><img src="../../media/visuals/fold.webp" width="100%" alt="256 balls. The two halves glide together and merge in pairs, leaving 128 sums, then 64, and so on for eight rounds, until one large ball is left. It reads 144."></picture></p>

Each ball is one value, and its volume is the amount. Here the 256 values are the densities of the [Sod tube](../euler/README.md#convergence). Eight rounds later their sum is 144, the mass the tube started with.

**Scans.** Each block of 256 is scanned in shared memory: at distances 1, 2, 4, ... 128, every lane `t >= distance` becomes `s[t - distance] + s[t]`. The block totals are scanned by the same whole procedure. In block `b >= 1` each element is then `scanned_total[b - 1] + local_sum`; block 0 gets no addition. The exclusive scan is the inclusive one moved up by one, bit for bit, with `+0.0` first.

The two groupings differ. For 256 elements that are zero except `2^54, 1` at positions 0 and 1 and `-2^54` at position 128, `reduce_sum` gives 1 and the last prefix sum gives 0. Neither is a left to right sum.

**NaN from arithmetic.** `reduce_sum`, `dot_product` and both scans return every NaN as `0x7ff8000000000000`. IEEE 754 leaves those bits open, and the GPU and the Arm CPU choose differently (payload when two NaNs meet, sign of the NaN made from opposite infinities).

**Maximum and minimum.** A NaN anywhere gives a NaN, with the bits of one of the input NaNs. `-0.0` equals `+0.0`, and the left side of the tree is kept, which is not always the lower index.

**Positions.** `argmin` and `argmax` return the lowest index among the winners, whatever order the GPU compares in. If any element is NaN, the first NaN wins. `-0.0` and `+0.0` tie. The value is `x[index]` bit for bit. So with both zero signs at the maximum, `argmax(x).value` can differ in sign from `reduce_max(x)`.

**Histogram.** A value with `lo <= v <= hi` goes to bin `trunc(((v - lo) / (hi - lo)) * bins)`, each step rounded to nearest. `v == hi` is counted in the last bin. A value on an inner edge goes to the upper bin when that arithmetic is exact; otherwise rounding decides, the same way every run. Values below `lo` or above `hi` (infinities included) and NaNs go in no bin. Counts plus `Outside` equal the input length.

## Check it

From the repository root, with the compiler that has the atomic add and with `OMC` set to a verified Omega compiler:

```sh
export BLOOD OMC
make -C gpu primitives-check        # host only: generated code and input refusals
make -C gpu primitives-test         # GPU: results, refusals and the controls
make -C gpu primitives-memcheck
make -C gpu primitives-racecheck
make -C gpu primitives-synccheck
make -C gpu primitives-check ARCH=sm_90a   # code generation only
```

The cases cover lengths 1, 2, 3, 255, 256, 257, 600, 1000, 65536, 65537 and 16777217 (four passes), repeated extrema in different blocks, signed zeros, NaN and infinities, cancellation, histogram edges and a histogram where almost every value lands in one bin. All files run in one process with one Workspace, sizes going up and down, and every case runs twice: the second run must return the same bytes without allocating. The sanitizers and controls leave out the 16,777,217 case.

The controls each break one rule in a copy of the sources and require a failure: a scan block offset that is one block early, the last index instead of the first on a tie, a plain load and store in place of the atomic add, NaN bits left as computed, a Workspace that reallocates on every call and a histogram that accepts `lo == hi`.

## Run your own data

`./primitives first.bin second.bin > results.bin`. A file is little-endian `u32 n`, `u32 bins`, `f64 lo`, `f64 hi`, then `n` doubles of x and `n` of y. For each file the output is: sum, max, min, dot (`f64`); argmin value and index, argmax value and index (`f64`, `u64`); the inclusive scan and the exclusive scan (`n` doubles each); `bins` counts, then below, above and nan (`u64`). `./primitives --refusals` runs the bad input calls.

## Not covered

The cleanup after a driver failure in the middle of an operation has no test of its own, because nothing forces such a failure on demand. The other-device refusal is untested, since the test machine has one GPU. H100 (`sm_90a`) is code generation only and has not run on hardware.
