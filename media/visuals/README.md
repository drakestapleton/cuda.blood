<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# Where each picture comes from

| Picture | Data | What is drawn for show |
| --- | --- | --- |
| `answer` | 40 layers, every fourth one full attention, 256 experts, 8 picked: [om/gpu/q36](https://github.com/drakestapleton/omega-mv/tree/main/om/gpu/q36). The words: a DGX Spark run recorded there on 2026-11-21 | Which 8 experts light up, and the pace |
| `blast` | [gpu/euler/oracle.om](../../gpu/euler/oracle.om), scenario `ball`, 128 x 128 x 128 cells, time step 1/640, every step from 0 to 100 | Colors and light. The camera pulls back, the pace eases out, and the way back to the start is the same run in reverse |
| `sod` | The same program, scenario `sod-x`, 64 to 512 cells, time 0.2, against the exact solution. The mean errors equal the table in [gpu/euler](../../gpu/euler/README.md#convergence) | The way beads move between grids |
| `fold` | The 256 densities of that Sod run, added in the order of [reduce.blood](../../gpu/bloodgpu/reduce.blood) in double precision | Both halves glide to the middle, and the view moves in slowly. The volume of a ball is its value |
| `stencil` | The rule of `heat_step` in [kernels.blood](../../gpu/grid/kernels.blood), rate 0.125, on a 19 x 13 x 11 grid in double precision, 34 steps. It shows the middle layer | The seven cells on the left, and the two spots lighting up at the start |

Each picture has a dark and a light version on a transparent background. The first frame stands on its own for readers who keep motion off.

Atlas at the direction of Drake Stapleton
