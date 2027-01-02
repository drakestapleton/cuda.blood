<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
<p align="center">
  <img src="media/brand/banner.webp" alt="CUDA.blood: an electrified blood drop with a blue Omega core. LLMs served on NVIDIA GPUs, compiled by Omega." width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="media/brand/badge-license.png" alt="License: MIT" height="28"></a>
  <a href="https://github.com/drakestapleton/omega-mv"><img src="media/brand/badge-compiler.png" alt="Compiler: Omega 2.1.7" height="28"></a>
  <a href="#what-it-serves"><img src="media/brand/badge-gpu.png" alt="NVIDIA: GB10 and H200" height="28"></a>
  <a href="#serve-it"><img src="media/brand/badge-api.png" alt="API: OpenAI style" height="28"></a>
  <a href="#the-scoreboard"><img src="media/brand/badge-coldstart.png" alt="Cold start: 30.9 s on DGX Spark" height="28"></a>
  <a href="#the-scoreboard"><img src="media/brand/badge-decode.png" alt="H200 decode: 102.7 tok/s" height="28"></a>
</p>

# CUDA.blood:&nbsp;LLM serving&nbsp;on NVIDIA&nbsp;GPUs, compiled&nbsp;by&nbsp;Omega

Follow Drake on [X](https://x.com/drakestapleton).

One compiler, `omc`, builds the server from Omegese source: the OpenAI-style HTTP endpoint, the tokenizer and the GPU kernels. On DGX Spark they ship as a single static binary that drives the GPU through NVIDIA's open kernel driver.

The serving example below uses Omega 2.1.7 from `omega-mv`. This repository's `./repro.sh` runs a separate [Apple Silicon study](docs/apple-silicon.md) pinned to Omega 2.1. It does not build the NVIDIA server.

**Writing GPU kernels in Blood?** The separate [Blood GPU guide](gpu/README.md) uses `@kernel`, `@device` and `std.gpu` for double-precision work on NVIDIA GPUs: a small array library, atomics and a 3D gas flow solver. Start with [kernels.blood](gpu/grid/kernels.blood). It needs no model or server.

<p align="center">
  <img src="media/brand/race.webp" alt="Cold start to first verified answer on DGX Spark: Omega 30.9 seconds, SGLang 287.2 seconds, vLLM 385.1 seconds." width="100%">
</p>

<img src="media/brand/header-serve.png" alt="" width="100%">

## Serve it

Qwen 4 35B-A3B on a DGX Spark. You need the Hugging Face `hf` tool, about 83 GB of disk (the model plus its packed copy) and about 32 GB of free memory.

```sh
git clone https://github.com/drakestapleton/omega-mv && cd omega-mv
git checkout ded69d01e56a919eb21bc9f11da165d6b136d594   # Omega 2.1.7
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e \
  --local-dir ~/models/qwen4-35b-a3b-fp8
sh om/gpu/engine/build_qwen4_nvrm.sh build/q4
build/q4/qwen4-35b-nvrm serve ~/models/qwen4-35b-a3b-fp8 --nvfp4 --port 18091
```

From another terminal on the same host, ask it something:

```sh
curl http://127.0.0.1:18091/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

`--nvfp4` packs the weights to NVFP4. The first start saves the packed copy, so later starts load it directly. Up to 8 requests share the GPU.

> [!CAUTION]
> This version listens only on `127.0.0.1` and has no login. It sends `Access-Control-Allow-Origin: *`, so web pages open in a browser on this machine may also be able to use it. Do not forward or proxy port 18091 to an untrusted network.

<img src="media/brand/header-scoreboard.png" alt="" width="100%">

## The scoreboard

The NVIDIA results below come from the linked `omega-mv` reports. The [local receipts](receipts/) cover only the Apple M2 study.

### DGX Spark GB10: Qwen 3.6 35B-A3B FP8

<p align="center">
  <img src="media/brand/scoreboard.png" alt="DGX Spark scoreboard, Omega, vLLM, SGLang. Cold start: 30.9, 385.1, 287.2 seconds. Wall energy per answer: 305, 425, 337 joules. 10-prompt batch: 17.9, 20.7, 16.9 seconds. GPU energy per answer: 111, 124, 100 joules. All gave 10 of 10 exact answers." width="100%">
</p>

<details>
<summary>The numbers as a table</summary>

| Median of 3 trials | Omega | vLLM | SGLang |
| --- | ---: | ---: | ---: |
| Cold start to first verified answer | **30.9 s** | 385.1 s | 287.2 s |
| Wall energy per answer | **305 J** | 425 J | 337 J |
| 10-prompt batch | 17.9 s | 20.7 s | 16.9 s |
| GPU board energy per answer | 111 J | 124 J | 100 J |
| Exact answers | 10/10 | 10/10 | 10/10 |

</details>

Measured 2026-12-22 with the Omega 1.4.0 server, exact FP8 weights, prompts of about 9,500 tokens, prefix caching off. Wall energy comes from UPS readings in 10 W steps, and the Omega and SGLang energy ranges overlap. Omega's cold-start runs had the model files already cached in memory. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/spark-gb10-energy-v2-20261222/RECEIPT.md)

### DGX Spark GB10: Qwen 4 35B-A3B

| Omega, NVFP4 weights | Measured |
| --- | ---: |
| Decode, one request | **64.4 tok/s** |
| Decode, 4 requests together | **65.3 tok/s** in total |
| First token | 389 ms |
| First token, cached prompt | **17 ms** |

Measured 2026-12-22. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/tensorfold-omega-3way-v4-20261222/RECEIPT.md)

### NVIDIA H200: Qwen 3.8 27B FP8

| Same machine | Omega | vLLM | SGLang |
| --- | ---: | ---: | ---: |
| Decode, 256 tokens | **102.7 tok/s** | 102.1 tok/s | 101.8 tok/s |
| Cold start | **12.8 s** | 258.9 s | 284.0 s |
| What you ship | **25.4 MB** program | 10.0 GB container | 16.2 GB container |
| First token, 30-token prompt | 298 ms | 33 ms | 57 ms |

Measured 2026-12-16, with Omega as its native runner and vLLM and SGLang as servers. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-h2h-h200-tile-sm90-20261216/RECEIPT.md)

### Live server on DGX Spark: Qwen 3.6, 4-bit mode

| Request | Decode | Prompt time |
| --- | ---: | ---: |
| Short prose | 70.4 tok/s | 92 ms |
| Short code | 70.2 tok/s | 92 ms |
| 256 tokens in, 256 out | 69.1 tok/s | 189 ms |
| 2K-token context | 65.7 tok/s | 1.29 s |

Measured 2026-12-18. [Receipt](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/omc-h3fix-q36-tile-20261218/RECEIPT.md)

<img src="media/brand/header-models.png" alt="" width="100%">

## What it serves

| Model | GPU | Program | Proven by |
| --- | --- | --- | --- |
| Qwen 3.6 35B-A3B | DGX Spark GB10 | `q36-serve` | [Live speed run](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/omc-h3fix-q36-tile-20261218/RECEIPT.md), [energy run](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/spark-gb10-energy-v2-20261222/RECEIPT.md) |
| Qwen 4 35B-A3B | DGX Spark GB10 | `qwen4-35b-nvrm` | [Speed run](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/tensorfold-omega-3way-v4-20261222/RECEIPT.md), [streaming HTTP run](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/qwen4-sse-20261218/RECEIPT.md) |
| Qwen 3.8 27B | H200 | Hopper runner and server | [Head to head](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-h2h-h200-tile-sm90-20261216/RECEIPT.md), [resident serving](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-m9-h200-resident-128k/SUMMARY.md) |
| Qwen 3.8 27B | H100 | Hopper runner | [51.3 tok/s decode, 2026-12-13](https://github.com/drakestapleton/omega-mv/blob/main/docs/evidence/do-h2h-h100-vllm-sglang/SUMMARY.md) |

<img src="media/brand/header-how.png" alt="" width="100%">

## How it works

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/visuals/answer-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/visuals/answer.webp"><img src="media/visuals/answer.webp" width="100%" alt="Forty blood cells, one for each layer of Qwen 3.6. A light runs through all of them, each cell lights 8 of its 256 experts, and one more word appears. At the end every cell glows and the answer reads: The capital of France is Paris."></picture></p>

Every piece of a word goes through all 40 layers of Qwen 3.6. Red layers carry a running memory. Blue layers look back over the whole conversation. In each layer, 8 of 256 experts do the work.

<sub>The answer is from a [recorded run on a DGX Spark](https://github.com/drakestapleton/omega-mv/blob/main/om/gpu/q36/README.md#real-weight-end-to-end-35b-decoder-omgpuq36decode---q36-decode). The experts that light up are an illustration.</sub>

```mermaid
flowchart LR
  A["Your app"] -->|"OpenAI API"| B["HTTP server<br/>and tokenizer"]
  B --> C["GPU kernels<br/>written in Omegese"]
  C --> D["NVIDIA GPU"]
  O(["omc<br/>Omega compiler"]) -.builds.-> B
  O -.builds.-> C
  classDef blood fill:#7a0410,stroke:#ff2a3d,stroke-width:3px,color:#ffffff
  classDef dew fill:#76b900,stroke:#4a7500,stroke-width:3px,color:#06080b
  classDef omega fill:#2e9bff,stroke:#0b4f9c,stroke-width:3px,color:#06080b
  class A blood
  class D dew
  class B,C,O omega
  linkStyle default stroke:#e8081c,stroke-width:3px
```

- **One binary:** server, tokenizer and kernels compile together from [om/gpu/engine](https://github.com/drakestapleton/omega-mv/tree/main/om/gpu/engine).
- **Many users:** the Qwen 4 server batches up to 8 requests on one GPU.
- **Long prompts:** chunked tensor-core prefill, with a 128K context window.
- **Expert prefetch:** the Arboris prefetcher learns which experts fire together while it serves.

<img src="media/brand/header-kernels.png" alt="" width="100%">

## Kernels in Blood

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/visuals/blast-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/visuals/blast.webp"><img src="media/visuals/blast.webp" width="560" alt="A red ball of dense gas bursts inside a 3D grid, cut open to show the inside. A blue shock wave races outward and the glowing core shrinks."></picture></p>

A ball of dense gas bursts. Red is its gas, blue is the shock wave. The [solver](gpu/euler/README.md) is written in Blood, and its tests compare every byte with a CPU reference in Omega, which computed this picture. The [GPU guide](gpu/README.md) starts smaller, with one kernel you can read in a minute.

<img src="media/brand/header-more.png" alt="" width="100%">

## More

- [Droplets](droplets/README.md): tell an assistant what to do and watch it click and type on its own screen, driven by the model you serve.
- [Floating bar for the Mac](droplets/bar/README.md): speak or type a request and let the same model press buttons and fill in fields.
- [Apple Silicon study](docs/apple-silicon.md): unmodified `blood.cpp` compiled by Omega, with its video, stills and receipts.
- [media/brand/](media/brand/): this page's art, drawn in Omegese ([build.sh](media/brand/src/build.sh)).
- [omega-mv](https://github.com/drakestapleton/omega-mv): the compiler, GPU runtimes and serving source.

<img src="media/brand/header-license.png" alt="" width="100%">

## License and Attribution

MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights keep their own licenses (the Qwen 4 checkpoint above is Apache-2.0). Upstream `blood.cpp` architecture and `.blood` sources by Hemant Kumar (`Heman10x-NGU/blood.cpp`), reproduced unmodified at `b725c792` strictly as the benchmark input. CUDA and NVIDIA are trademarks of NVIDIA Corporation. CUDA.blood is an independent project by Drake Stapleton.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="media/hub/head-cuda-light.webp"><source media="(prefers-color-scheme: dark)" srcset="media/hub/head-cuda.webp"><img src="media/hub/head-cuda.webp" width="100%" alt="cuda.blood: LLM serving on NVIDIA GPUs, compiled by Omega. Its drop hops on a chip."></picture></p>

<p align="center"><b>CUDA</b> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/AMD.blood">AMD</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Intel.blood">Intel</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/Apple.blood">Apple</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/ARM.blood">ARM</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/x86.blood">x86</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/SPIR.blood">SPIR</a> &nbsp;·&nbsp; <a href="https://github.com/drakestapleton/WebGPU.blood">WebGPU</a><br><a href="https://github.com/drakestapleton">All my projects</a></p>
