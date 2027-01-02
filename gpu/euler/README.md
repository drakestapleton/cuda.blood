<!-- SPDX-License-Identifier: MIT -->
# 3D compressible gas flow on the GPU, written in Blood

This solves the Euler equations of an ideal gas (gamma 1.4) on a uniform 3D grid in double precision. [kernels.blood](kernels.blood) is the device code, [main.blood](main.blood) builds the initial state, runs the time loop and writes the result, and [oracle.om](oracle.om) is a separate CPU implementation in Omega that must produce the same file, byte for byte.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="../../media/visuals/blast-light.webp"><source media="(prefers-color-scheme: dark)" srcset="../../media/visuals/blast.webp"><img src="../../media/visuals/blast.webp" width="560" alt="A red ball of dense gas bursts inside a 3D grid, cut open to show the inside. A blue shock wave races outward and the glowing core shrinks."></picture></p>

The `ball` scenario on 128 x 128 x 128 cells, from time 0 to 0.156. Red is the gas that started in the ball, brighter where it is denser. Blue is the air the shock wave has reached, brighter where the pressure is higher. One eighth is cut away. [oracle.om](oracle.om) computed these cells.

## Run it

```
euler SCENARIO NX NY NZ DT STEPS OUTPUT
```

| Argument | Meaning |
| --- | --- |
| `SCENARIO` | `sod-x`, `sod-y`, `sod-z`, `smooth`, `ball` or `uniform` |
| `NX NY NZ` | cells along each axis, each at least 1, at most 4294967040 cells in all |
| `DT` | time step, a finite number above zero |
| `STEPS` | number of time steps, 0 to 9223372036854775806 |
| `OUTPUT` | file to write |

For example, `euler sod-x 256 1 1 0.00078125 256 sod.bin` takes the Sod shock tube to time 0.2.

Cells are cubes of width `h = 1 / max(NX, NY, NZ)`, so the longest side of the domain has length 1. The time step is used as given. There is no automatic step control. Choose `DT` so that `DT * (|velocity| + sound speed) / h` stays well below 1 in every cell. The tests use about 0.44.

Invalid arguments are refused with a message and a failing exit status before the GPU driver is touched. Memory that cannot be allocated fails the run.

A density or pressure that is not finite and positive stops the run, writes no file and names the first such cell:

```
euler: nonphysical state in stage 1 of step 1 at cell x=31 y=0 z=0 index 31: density -0.10146649052618306 pressure 3.158358536211642
```

### Scenarios

Distances are measured from the middle of the domain: along x, `dx = ((2i + 1) - NX) / (2 max(NX, NY, NZ))`, and the same along y and z. `radius2` is the sum of `dx*dx`, `dy*dy`, `dz*dz`. Initial states are computed on the host and uploaded.

| Scenario | Density, velocity, pressure |
| --- | --- |
| `sod-x` | `1, 0, 1` where `2i + 1 < NX`, otherwise `0.125, 0, 0.1` |
| `sod-y`, `sod-z` | the same along y and z |
| `smooth` | density `1 + 0.5 (1 - s)^3` where `s = radius2 / 0.09 < 1`, otherwise 1; velocity `(0.5, 0.25, -0.125)`; pressure 1 |
| `ball` | `1, 0, 1` where `radius2 < 0.04`, otherwise `0.125, 0, 0.1` |
| `uniform` | density 1, velocity `(0.5, -0.25, 0.125)`, pressure 1 |

### Output file

All values are little-endian.

| Bytes | Content |
| --- | --- |
| 0 to 7 | the characters `BEUL0001` |
| 8, 12, 16, 20 | `u32` NX, NY, NZ and scenario number (the order in the table of arguments, from 0) |
| 24 | `u64` steps |
| 32 | `f64` time step |
| 40 on | five arrays of `NX NY NZ` doubles: density, x, y and z momentum, total energy |

Within each array x varies fastest: cell `(i, j, k)` is element `(k NY + j) NX + i`.

## The scheme

The state buffers are structure of arrays: field `f` of cell `c` is element `f N + c`, with `N = NX NY NZ` and the field order of the output file. Device code forms these positions in 64-bit integers. Three buffers of `5 N` doubles (state, first-stage state, primitive values) and one `u64` flag are allocated once and reused by every step. A 256 x 256 x 256 grid takes 2,013,265,928 bytes of device memory.

A time step is the two-stage, second-order strong stability preserving Runge-Kutta method:

```
u1 = u - lambda D(u)
u  = 0.5 u + 0.5 (u1 - lambda D(u1))
```

`lambda = DT * max(NX, NY, NZ)`, computed once on the host. `D` is the sum over the three directions of (flux through the upper face minus flux through the lower face). The method is unsplit.

### Boundary

The boundaries are transmissive: a neighbor index outside the grid is replaced by the edge cell. This is the same as two layers of ghost cells that copy the edge value. The slope of such a ghost cell is zero.

### Order of arithmetic

Only `+ - * /`, `sqrt` and comparisons are used, every expression is evaluated exactly as written here, and no multiply and add are fused. This is what lets the Omega program reproduce the results exactly.

1. **Sum of three**, written `sum3(a, b, c)` below. Sort the three into `p <= q <= r`, then `0.5 * (((p + q) + r) + ((r + q) + p))`. The result does not depend on the order of the arguments, and negating all three negates it.
2. **Primitive values.** `u = mx / rho`, `v = my / rho`, `w = mz / rho`, `p = 0.4 * (E - 0.5 * sum3(mx*u, my*v, mz*w))`.
3. **Velocity order per direction.** Normal and two tangential components: x uses `(u, v, w)`, y uses `(v, w, u)`, z uses `(w, u, v)`.
4. **Slopes** of each primitive value, with `a = q[i] - q[i-1]` and `b = q[i+1] - q[i]` (van Leer limiter): `(2 * (a*b)) / (a + b)` if `a*b > 0`, otherwise 0.
5. **Face states** at face `i + 1/2`: left `q[i] + 0.5 * s[i]`, right `q[i+1] - 0.5 * s[i+1]`.
6. **Conserved values and flux** of a face state `(rho, un, t1, t2, p)`:
   `U = (rho, rho*un, rho*t1, rho*t2, p / 0.4 + 0.5 * (rho * sum3(un*un, t1*t1, t2*t2)))` and
   `F = (U[1], U[1]*un + p, U[1]*t1, U[1]*t2, un * (U[4] + p))`.
7. **HLLC flux.** `a = sqrt((1.4 * p) / rho)` on each side. `SL = min(uL - aL, uR - aR)`, `SR = max(uL + aL, uR + aR)`. If `SL > 0` the flux is `FL`; if `SR < 0` it is `FR`. Otherwise `qL = rhoL * (SL - uL)`, `qR = rhoR * (SR - uR)` and
   `S* = ((pR - pL) + (qL*uL - qR*uR)) / (qL - qR)`.
   The star flux of side K is `FK + SK * (U* - UK)`, with `k = qK / (SK - S*)` and
   `U* = (k, k*S*, k*t1, k*t2, k * (UK[4] / rhoK + (S* - uK) * (S* + pK / qK)))`.
   `S* > 0` takes the left star flux, `S* < 0` the right one, and `S* = 0` takes `0.5 * (left + right)`.
8. **Differences.** For each direction, upper face flux minus lower face flux, with momentum components put back into x, y, z order. Then each of the five is `sum3(x difference, y difference, z difference)`.
9. **Update**, per component: `u1 = u - lambda * D`, then `u = 0.5 * u + 0.5 * (u1 - lambda * D1)`.

The square root is `std.f64.sqrt`. In the generated PTX it is `sqrt.rn.f64`, the correctly rounded IEEE 754 square root (PTX ISA 9.4, pages 209 and 210). Every `f64` add, subtract, multiply and divide carries `.rn`, and the PTX manual says an instruction with an explicit rounding mode is treated conservatively by the optimizer and not fused (pages 186 to 191). `ptxas` expands divide and square root into sequences that contain `DFMA`. With those two operations removed from the PTX, the machine code has no `DFMA` at all, and `euler-check` tests that.

### Detecting a bad state

The kernel that computes primitive values also checks density and pressure. Failing cells use atomic compare-and-swap to replace a zero flag with the launch number. Later launches can recompute scratch values but cannot overwrite the flag or advance the state. The host synchronizes once, after the last step, reads the flag and, if set, downloads the state that failed and reports its first bad cell. No synchronization is needed inside the time loop.

## Test it

The targets are in [mk/euler.mk](../mk/euler.mk). Paths to `BLOOD` and `OMC` are absolute.

```sh
make -C gpu euler-check     BLOOD="$BLOOD" OMC="$OMC"
make -C gpu euler-test      BLOOD="$BLOOD" OMC="$OMC"
make -C gpu euler-memcheck  BLOOD="$BLOOD" OMC="$OMC"
make -C gpu euler-racecheck BLOOD="$BLOOD" OMC="$OMC"
make -C gpu euler-synccheck BLOOD="$BLOOD" OMC="$OMC"
make -C gpu euler-large     BLOOD="$BLOOD" OMC="$OMC"
```

`euler-check` uses no GPU. It inspects the PTX and machine code, generates code for H100 (`sm_90a`, code generation only), checks the exact Sod solver and checks every refusal. The other targets open a CUDA device, fail on any new Xid line in the kernel log and write their artifacts under a fresh directory (`EULER_OUT`). If a context cannot be opened because the device is out of memory, the script waits and says so.

`euler-test` covers:

* Output equal to the CPU reference byte for byte, all scenarios on non-cubic grids.
* A uniform moving state unchanged bit for bit after 40 steps.
* Symmetry, described below.
* A stopped run for a time step that is too large, with the same bad cell as the reference.
* The Sod convergence series.
* Deliberately wrong solvers that must be caught: a wrong sign in the energy flux, two swapped momentum components, first order in place of second, and a sum of three without its second pass.

The sanitizer targets repeat four small cases under Compute Sanitizer and compare the output with the reference. The kernels use no shared memory or barriers, so `racecheck` and `synccheck` have little to examine. The flag that reports a bad state is written to global memory by any failing thread, always with the same value, and `racecheck` does not cover global memory.

### Symmetry

These hold exactly, for the reason given:

* **Sod along x, y and z** are the same result with the axes renamed. Transverse differences are exactly zero, so the order of the other terms cannot matter.
* **Pressure ball, axis permutations.** The initial state is unchanged by permuting axes and every place where three directions or components are added goes through `sum3`.
* **Pressure ball, mirroring** along each axis. The momentum along that axis changes sign and everything else is unchanged. This needs `sum3` to be sign-symmetric, the strict comparisons and averaged star flux in HLLC, and slopes that change sign exactly.

Momentum values are compared as numbers, so a momentum of zero may be `+0.0` on one side and `-0.0` on the other.

### Convergence

Sod shock tube along x to time 0.2 with `DT * n = 0.2`. The error is the mean over cells of the absolute difference between computed and exact density at the cell center. Measured on an NVIDIA GB10 and computed by `oracle.om`, verified on 2027-01-01 (UTC):

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="../../media/visuals/sod-light.webp"><source media="(prefers-color-scheme: dark)" srcset="../../media/visuals/sod.webp"><img src="../../media/visuals/sod.webp" width="100%" alt="Red beads from the solver settle onto the blue exact curve as the grid grows from 64 to 128, 256 and 512 cells. The steps get sharper each time."></picture></p>

| Cells | L1 density error | Observed order |
| --- | --- | --- |
| 64 | 8.408e-3 |  |
| 128 | 4.238e-3 | 0.988 |
| 256 | 2.328e-3 | 0.864 |
| 512 | 1.334e-3 | 0.803 |

The solution has a shock and a contact discontinuity, so an observed order near 1 or below is expected from a limited second-order scheme. The deliberately first-order variant gives `2.734e-2, 1.780e-2, 1.126e-2, 7.187e-3` (orders 0.619, 0.660, 0.647).

On the same date `euler-large` ran the pressure ball on 256 x 256 x 256 cells for 3 steps on that GB10 and matched the CPU reference byte for byte.

## Sources

* E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd edition, Springer, 2009: the exact Riemann solution (chapter 4), HLLC and wave speed estimates (chapter 10), limiters and MUSCL schemes (chapters 13 and 14).
* S. F. Davis, Simplified second-order Godunov-type methods, *SIAM J. Sci. Stat. Comput.* 9 (1988) 445: the wave speed bounds.
* B. van Leer, Towards the ultimate conservative difference scheme II, *J. Comput. Phys.* 14 (1974) 361, and V, *J. Comput. Phys.* 32 (1979) 101: the limiter and MUSCL.
* C.-W. Shu and S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes, *J. Comput. Phys.* 77 (1988) 439: the Runge-Kutta method.
* G. A. Sod, A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws, *J. Comput. Phys.* 27 (1978) 1: the shock tube.
* The exact solution is also explained in [the Euler chapter of Riemann Problems and Jupyter Solutions](https://www.clawpack.org/riemann_book/html/Euler.html).
