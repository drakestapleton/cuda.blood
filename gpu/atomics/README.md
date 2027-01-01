<!-- SPDX-License-Identifier: MIT -->
# GPU atomics in Blood

[atomics.patch](../atomics.patch) adds atomic read-modify-write operations on global memory to `std.gpu`. It applies on top of [sm121.patch](../sm121.patch) against Blood [PR 11844](https://github.com/anomalyco/blood/pull/11844) at `324484f4`. The patched source is under the [upstream license](../LICENSE.blood).

## Operations

Fifteen functions, each returning the value the address held just before the operation.

| Function, for `T` in `u32`, `u64`, `f64` | Arguments | PTX instruction (`atom.relaxed.gpu.global` plus) |
|---|---|---|
| `atomic_add_g_T` | `addr: u64, v: T` | `add.u32`, `add.u64`, `add.f64` |
| `atomic_min_g_T` | `addr: u64, v: T` | `min.u32`, `min.u64`, compare-and-swap loop for `f64` |
| `atomic_max_g_T` | `addr: u64, v: T` | `max.u32`, `max.u64`, compare-and-swap loop for `f64` |
| `atomic_xchg_g_T` | `addr: u64, v: T` | `exch.b32`, `exch.b64`, `exch.b64` |
| `atomic_cas_g_T` | `addr: u64, expected: T, desired: T` | `cas.b32`, `cas.b64`, `cas.b64` |

Pass the address of a global buffer element, for example `buf.addr + 4 * i` for `u32` or `buf.addr + 8 * i` for `f64`. The address must be naturally aligned.

### What they guarantee

* **Atomic across the device.** The `.gpu` scope covers every thread of the program on the same device. It does not cover the host or a second GPU.
* **Relaxed.** They order no other memory access. To publish data to another thread, synchronize separately.
* **Not mixed with plain access.** A plain load or store that races with an atomic on the same word is a data race. Neither this library nor the checks below make that safe.
* **Integer add wraps.** `add.f64` rounds to nearest even, so a sum of inexact values depends on the order in which threads arrive.
* **`f64` exchange and compare-and-swap work on the 64 bits.** `-0.0` does not match `0.0`. A NaN matches only the same bit pattern.
* **The result may be ignored.** The operation still happens.

### `f64` minimum and maximum

The result depends only on the set of values, never on the order of arrival.

* Numbers are ordered as in IEEE 754 totalOrder, so `-0.0` is below `+0.0`.
* A NaN replaces any number, for both minimum and maximum.
* Among NaNs, the larger unsigned 64-bit pattern wins.
* NaN payloads and signaling bits are stored unchanged.

This differs from the PTX `min` and `max` instructions, which have no `f64` atomic form in any case. The loop reads the word with `ld.relaxed.gpu`, compares bit patterns as integers and retries with `cas.b64`. No floating-point compare takes part, so a NaN in memory cannot keep it spinning. A retry means that another write reached the word first. While only minimum or only maximum operations use a word, the word moves in one direction, so the number of retries is bounded by the number of competing improvements. Other operations on the same word at the same time keep the loop lock-free but without that bound. When the operand does not improve the word, nothing is written.

## Instruction facts

From the PTX ISA manual, release 9.4. Page numbers are pages of the PDF.

* `atom` syntax and qualifiers: pages 461 to 462. `.sem` defaults to `.relaxed` and `.scope` to `.gpu`; this patch writes both.
* Table 41, page 463: `add` takes `.u32`, `.u64` and `.f64`; `min` and `max` take `.u32` and `.u64`; `exch` and `cas` take `.b32` and `.b64`. There is no `.f64` minimum, maximum, exchange or compare-and-swap.
* Page 466: `add.f64` needs `sm_60`; the `.sem` qualifier needs `sm_70`.
* Page 119: the `.gpu` scope. Page 121: two atomics are atomic against each other only if each scope includes the other thread.

## How the compiler treats them

Each operation is one entry in the builtin table with the side-effect flag and a memory clobber. LLVM therefore keeps a call whose result is unused, does not merge two calls into one and does not move other memory accesses across it. The calls are not marked convergent.

Compiler tests in `compiler/llvm/nvptx_tests.blood` check the table, the emitted text of all fifteen, that an unused result is retained and that wrong value, result and address types are refused.

## Run it

From the repository root. Use absolute paths and a new toolchain directory. The compiler and sanitizer settings are the ones in [the GPU guide](../README.md).

```sh
make -C gpu -f Makefile -f mk/atomics.mk atomics-bootstrap ARCHIVE="$ARCHIVE" SEED="$SEED" TOOLCHAIN="$TC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-compiler-test TOOLCHAIN="$TC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-check     TOOLCHAIN="$TC" OMC="$OMC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-test      TOOLCHAIN="$TC" OMC="$OMC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-memcheck  TOOLCHAIN="$TC" OMC="$OMC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-racecheck TOOLCHAIN="$TC" OMC="$OMC"
make -C gpu -f Makefile -f mk/atomics.mk atomics-synccheck TOOLCHAIN="$TC" OMC="$OMC"
```

`atomics-check` needs no GPU. It inspects the PTX and machine code, rejects empty results and confirms that wrong types are compile errors.

The GPU targets run all cases on one device context. On a busy device the driver can be unable to allocate that context (`cuDevicePrimaryCtxRetain failed with error 2`). The targets print each such failure and try again, at most 30 times. No other failure is retried.

## What the GPU test does

[kernels.blood](kernels.blood) launches 64 blocks of 256 threads. The blocks wait for one another and then each thread applies twelve operations to four to six shared words. [oracle.om](oracle.om) writes the inputs and judges the outputs. It shares no code with the kernels.

The order in which threads reach a word is not fixed, so the checker accepts only results that some serial order of the operations could produce.

| Operation | Check |
|---|---|
| add, add through a compare-and-swap loop | sorted by returned value, each value is the previous one plus its operand, ending at the final value. For unit `u32` increments the returned values are a permutation |
| exchange | every value goes in once and comes out once along one path from the initial value to the final one |
| compare-and-swap | exactly one winner if the word held the expected value, none if it differed, and every other thread saw the value then in memory |
| minimum, maximum | the operations that changed the word form one strictly improving chain, every other one saw a value on that chain that it does not improve, and the final value is the best of all inputs |
| results ignored | the final words alone |

For the three chain checks the program also counts how often consecutive operations came from different blocks. Blocks that ran one after another would give 63 changes, and the checker requires at least 512.

The values include `u64` words that differ only above bit 31, unsigned words with the top bit set, signaling and quiet NaN payloads of both signs, both zeros, infinities and negative numbers.

### Controls

Every case also runs twice more: once with a plain load and store in place of the atomic, and once with a real atomic that does the wrong operation. The checker must reject all of them.

## Limits

* Compute Sanitizer's `racecheck` looks for hazards in shared memory only. A clean run says nothing about these global atomics. The evidence for them is the checks above.
* The GPU tests run on the DGX Spark target, `sm_121`. For `sm_90a`, `atomics-check` covers code generation only.
* The operations cover global memory with relaxed ordering and device scope. There are no shared-memory, signed, `f32` or acquire and release forms.
