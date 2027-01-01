<!-- SPDX-License-Identifier: MIT -->
# Blood kernels against CUDA C++

[heat.cu](heat.cu) is a CUDA C++ twin of `heat_step` in [../grid/kernels.blood](../grid/kernels.blood): same order of arithmetic, same index widths, same 16 x 4 x 2 blocks. It is a measuring instrument and nothing else uses it. [main.blood](main.blood) is the Blood timing driver. [gen.om](gen.om) makes the input field and computes the expected bytes on the CPU. [stats.om](stats.om) calculates every statistic from the raw sample file.

## Run it

You need the Blood compiler from the [main GPU guide](../README.md), a native Omega compiler, CUDA Toolkit tools and an NVIDIA device with memory for two 256 cubed fields of doubles.

```sh
export BLOOD_CC="$(command -v clang-18)"
export BLOOD_PTXAS="$(command -v ptxas)"
make -C gpu bench-check    BLOOD="$BLOOD" OMC="$OMC"
make -C gpu bench-sanitize BLOOD="$BLOOD" OMC="$OMC"
make -C gpu bench          BLOOD="$BLOOD" OMC="$OMC"
```

Each command writes to a new directory under `gpu/build/`. `bench-check` takes no timing. `bench` runs the check first, then writes `samples.txt`, `results.txt`, `facts.txt` and `state.log`.

## Method

* **Correctness first.** At 256 cubed, the Blood and the non-fused CUDA heat outputs must be byte-identical to the Omega reference. The three reductions must be byte-identical to an Omega reference that adds in the same tree order. The default (fused) CUDA build rounds differently, so it must stay within 1e-12 relative.
* **Controls.** A twin built with one changed coefficient must be rejected by the byte comparison. `stats.om` must reject a sample file with a missing sample, a zero or a negative value.
* **Timing.** One sample is the host clock around a batch of steps, with a device synchronization before and after, divided by the number of steps. A step is one heat update, or one whole call of a [bloodgpu](../bloodgpu) reduction with all its passes and the read of the result.
* **Warm-up.** Each timed process runs one extra first batch, which is not counted.
* **Interleaving.** In each pass every side of the heat stencil runs once, then each reduction. The order reverses from one pass to the next.
* **Verdict.** A difference between two medians counts only if it is larger than the spread, which is the full range of samples of the noisier side. Otherwise the result is inconclusive.
* **Shared device.** A process that fails to start for lack of device memory is started again after five seconds and counted. It contributes no samples.

Adding a kernel takes a row function and one arm of `row` in `main.blood`, a check and a `plan` line in [run.sh](run.sh).

## Fused multiply-add

Blood emits a separate multiply and add. `@kernel(fast_math: true)` on these kernels, built with Clang 18, produced no `fma.f64` either, so there is no fused Blood row. The matched pairing is Blood against CUDA with `-fmad=false`. The CUDA default is listed next to it as unmatched arithmetic.

## Results

Target for both runs: NVIDIA GB10, `sm_121`, driver 580.173.02, Clang 18, CUDA Toolkit 13.0.88. 256 cubed doubles, 3 rounds of 4 passes of 3 counted batches, 20 steps per batch. A ratio below 1 means a lower Blood time.

### Run 2, mostly quiet device

Run started 2027-01-01T05:31 UTC at revision `ec41736`, with the compiler built by `make bootstrap` (all three patches). `nvidia-smi` showed 0 to 1 percent utilization around the rounds, and 63 percent after the last one.

| Kernel | Side | Samples | Median ms per step | Min | Max |
|---|---|---:|---:|---:|---:|
| heat_step | Blood | 36 | 1.317 | 1.246 | 1.740 |
| heat_step | CUDA, `-fmad=false` | 36 | 1.326 | 1.203 | 93.654 |
| heat_step | CUDA, default (fused) | 36 | 1.310 | 1.242 | 1.573 |
| reduce_sum | Blood, whole library call | 36 | 0.746 | 0.653 | 1.762 |
| reduce_max | Blood, whole library call | 36 | 0.665 | 0.549 | 0.777 |
| dot_product | Blood, whole library call | 36 | 1.192 | 1.122 | 1.673 |

| Comparison | Ratio of medians | Median of paired ratios (range) | Pairs with Blood faster | Verdict |
|---|---:|---:|---:|---|
| heat_step, Blood / CUDA `-fmad=false` | 0.993 | 0.992 (0.019 to 1.042) | 9 of 12 | **No difference shown** |
| heat_step, Blood / CUDA default | 1.005 | 1.014 (0.899 to 1.041) | 5 of 12 | **No difference shown** |

The medians differ by 0.009 ms and 0.006 ms, which is less than the spread of the samples. The CUDA side has one disturbed batch of 93.654 ms, which is where the ratio of 0.019 comes from. The reductions have no CUDA twin, so they are timings only.

Correctness on the same build passed, including both controls. Two process starts were repeated for lack of device memory. The kernel log gained **two Xid 109 lines during the timing and one during the check before it** (`XID_DELTA` 2 and 1). All three name another program on the shared device, and that program showed the same fault hours before this run. Because of them this run is not a fault-free receipt. The correctness checks passed with `XID_DELTA=0` in the separate `verify` run of the same revision.

SHA-256 of `samples.txt`: `f4a6780e5fa526ed1f14866cdfcf7f617fb3cf1bbd1b6bac83ef0c8fe9713419`.

### Run 1, busy device

Run started 2027-01-01T05:01 UTC at revision `764d943`, with `sm121.patch` only. In that revision the reductions were launched directly from the grid kernels and the result was not read back, so those rows do not compare with run 2.

**The device was shared and busy.** `nvidia-smi` showed 73 to 96 percent utilization by other compute processes around the rounds, and single samples of one kernel differ by more than a factor of one hundred. These times include waiting for the other jobs. They are not the speed of the kernels on an idle GB10.

| Kernel | Side | Samples | Median ms per step | Min | Max |
|---|---|---:|---:|---:|---:|
| heat_step | Blood | 36 | 75.296 | 13.472 | 129.980 |
| heat_step | CUDA, `-fmad=false` | 36 | 87.680 | 33.284 | 128.395 |
| heat_step | CUDA, default (fused) | 36 | 80.228 | 24.225 | 137.409 |
| reduce_sum | Blood | 36 | 46.555 | 1.782 | 83.048 |
| reduce_max | Blood | 36 | 35.119 | 12.631 | 63.686 |
| dot_product | Blood | 36 | 73.217 | 1.151 | 121.608 |

| Comparison | Ratio of medians | Median of paired ratios (range) | Pairs with Blood faster | Verdict |
|---|---:|---:|---:|---|
| heat_step, Blood / CUDA `-fmad=false` | 0.858 | 0.907 (0.572 to 1.860) | 9 of 12 | **Inconclusive** |
| heat_step, Blood / CUDA default | 0.938 | 0.995 (0.718 to 1.664) | 6 of 12 | **Inconclusive** |

The difference between medians is 12.4 ms and 4.9 ms, far inside a spread of 116.5 ms. These samples do not show that either side is faster. The reductions have no CUDA twin, so they are timings only.

Correctness passed, including both controls. Three process starts were repeated for lack of device memory, two during the check and one during timing. No new Xid messages (`XID_DELTA=0`). `bench-sanitize` runs `memcheck`, `racecheck` and `synccheck` on every timed program at 32 cubed (`MICROKERNEL_SASS_PASS`, not a full workload); no fault is injected to test the sanitizers themselves.

### Compiled code

| Build | Kernel | Registers | Spill bytes | Code bytes | Instructions |
|---|---|---:|---:|---:|---:|
| Blood | heat_step | 26 | 0 | 1920 | 76 |
| CUDA `-fmad=false` | heat_step | 26 | 0 | 1792 | 72 |
| CUDA default | heat_step | 26 | 0 | 1664 | 70 |
| Blood | reduce_sum | 14 | 0 | 768 | 40 |
| Blood | reduce_max | 18 | 0 | 1024 | 48 |
| Blood | dot_product | 16 | 0 | 896 | 44 |

For the heat stencil, Blood and non-fused CUDA have the same work in SASS: 7 loads, 7 `DADD`, 2 `DMUL`, 1 store, 26 registers. Blood has four more instructions, in the boundary tests (more separate exits) and the address calculation (more `LEA` and `IADD`). The fused CUDA build replaces two multiply and add pairs with two `DFMA`.

The numbers are the same in both runs. Raw files are kept outside the repository. SHA-256 of `samples.txt` of run 1: `75c63277424e1d4f4790ee90d3b2c01801a835cf3e975c5ff6f147d2230f1d41`.

## Third-party workloads

[jjjrmy/suppressor-sim](https://github.com/jjjrmy/suppressor-sim/tree/d4cf34400c1af4e936ff2c179a4e206f8f9bec39/blood-gpu-test) by jjjrmy holds a heat stencil and a 3D Euler step, each in Blood and in CUDA C++, with results on an H100. That code is licensed AGPL-3.0 and is **not included** here. None of it is copied into this repository. It was built and run outside it, with Clang 18 in place of Clang 23 and the PR compiler with `sm121.patch`.

### Same results

Run on the GB10 on 2027-01-01 (UTC), `XID_DELTA=0`. Each output file was compared byte for byte.

| Case | Blood against CUDA, both without fused multiply-add | Both fused |
|---|---|---|
| Heat, 64 cubed 200 steps and 256 cubed 4 steps | identical | identical |
| Euler, smooth flow, 64 cubed 100 steps and 256 cubed 1 step | identical | within 6e-14 |
| Euler, pressure ball, 64 cubed 100 steps and 256 cubed 1 step | identical | within 4.5e-15 |

As a control, the fused and the separate heat results do differ. On the Sod shock tube with 256 cells all seven Euler builds have the same density error to the printed digits, 2.29255e-3.

### Time, one pass on a busy device

Started 2027-01-01T05:36 UTC at 256 cubed, 50 steps per batch for heat and 3 for Euler, 3 counted batches. `nvidia-smi` showed 84 percent utilization at the start, so these are not the speeds of an idle GB10. Three rounds of two passes were planned. The run stopped in the second pass, when other jobs starved one process past its time limit, and single steps took up to 13 seconds. Only the complete first pass is listed. **Treat it as provisional.**

| Build | Heat, ms per step | Euler, smooth flow | Euler, pressure ball |
|---|---:|---:|---:|
| Blood, separate | 2.031 | 571.6 | 416.1 |
| CUDA, separate | 2.063 | 326.8 | 431.4 |
| Blood, fused | 1.926 | 564.3 | 367.7 |
| CUDA, fused | 2.072 | 296.7 | 368.3 |
| Blood, limiter branch forced | | 345.4 | 379.4 |
| Blood, limiter guarded | | 560.6 | 368.5 |
| Blood, contract flag only | | 506.8 | 313.1 |

* Heat and the pressure ball: no difference shown between Blood and CUDA with the same arithmetic.
* Smooth flow: Blood took 1.75 times as long as CUDA. With the limiter branch forced the ratio is 1.06, which is inside the spread. That points to the lost branch described below. jjjrmy saw a gap in the same direction on the H100.

SHA-256 of the samples of that pass: `d27be0426950dabeeaf2f1898580bd934c18452870e915e027219361cb5ff905`.

### Compiled code of these programs

What the compiled code shows (2027-01-01 UTC, `sm_121`, Blood with Clang 18, CUDA 13.0.88). Instructions are counted in the SASS of the kernel function without NOP padding.

| Kernel build | Registers | Spill bytes | Instructions | Code bytes |
|---|---:|---:|---:|---:|
| heat, Blood, separate | 26 | 0 | 70 | 1792 |
| heat, CUDA, separate | 26 | 0 | 67 | 1792 |
| heat, Blood, fused by a compiler wrapper | 26 | 0 | 68 | 1664 |
| heat, CUDA, fused | 26 | 0 | 65 | 1664 |
| Euler, Blood, separate | 132 | 0 | 3926 | 161280 |
| Euler, CUDA, separate | 144 | 0 | 4322 | 171392 |
| Euler, Blood, limiter branch forced | 248 | 0 | 4571 | 174976 |
| Euler, Blood, limiter guarded | 132 | 0 | 4268 | 167936 |
| Euler, Blood, fused by contract flag, no fast math | 150 | 0 | 3935 | 151680 |
| Euler, Blood, fast math and contract flag | 106 | 0 | 1818 plus 7 functions | 58368 plus 7 functions |
| Euler, CUDA, fused | 144 | 0 | 4165 | 159104 |

* The slope limiter is a conditional division (`blood/euler/kernel.blood` line 46, `cuda/euler.cu` line 26 in that repository). nvcc keeps the branch. Blood with Clang 18 turns it into a select, so the division runs in every case: the PTX has 14 `bra` and 107 `selp.f64` against 72 and 62 for CUDA.
* With `fast_math: true`, the Blood device functions of the Euler step are no longer inlined (320 bytes of stack, 7 called functions). In the LLVM IR the kernels gain a denormal mode attribute that the functions do not have, which is the likely reason. This has not been isolated.
