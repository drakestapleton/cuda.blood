# SPDX-License-Identifier: MIT
# Blood kernels against a CUDA C++ twin on a physical device.
# Use after the main Makefile:  make -C gpu -f Makefile -f mk/bench.mk bench-check
NVCC ?= /usr/local/cuda/bin/nvcc
BENCH_DIR ?= $(run)
bench_dir := $(abspath $(BENCH_DIR))
bench_cuda := "$(NVCC)" -O3 -std=c++17 -arch=$(ARCH)

.PHONY: bench-build bench-check bench-sanitize bench

bench-build:
	test -n "$(host)"
	mkdir -p "$(dir $(bench_dir))"
	mkdir "$(bench_dir)" "$(bench_dir)/pkg"
	cp grid/kernels.blood bench/main.blood bench/package.blood "$(bench_dir)/pkg/"
	cp -R bloodgpu "$(bench_dir)/bloodgpu"
	printf '%s\n' 'Workspace { members: ["bloodgpu", "pkg"] }' > "$(bench_dir)/workspace.blood"
	cd "$(bench_dir)/pkg" && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd "$(bench_dir)/pkg" && BLOOD_NVPTX_PTXAS_LOG="$(bench_dir)/blood.ptxas" \
	  BLOOD_NVPTX_DUMP_PTX="$(bench_dir)/blood.ptx" "$(BLOOD)" build grid --emit=cubin --gpu-arch="$(ARCH)" -o "$(bench_dir)/blood.cubin"
	cd "$(bench_dir)/bloodgpu" && BLOOD_NVPTX_PTXAS_LOG="$(bench_dir)/bloodgpu.ptxas" \
	  BLOOD_NVPTX_DUMP_PTX="$(bench_dir)/bloodgpu.ptx" "$(BLOOD)" build bloodgpu --emit=cubin --gpu-arch="$(ARCH)" -o "$(bench_dir)/bloodgpu.cubin"
	cd "$(bench_dir)/pkg" && "$(BLOOD)" build grid.main -o "$(bench_dir)/blood"
	$(bench_cuda) -fmad=false -o "$(bench_dir)/cuda_sep" bench/heat.cu
	$(bench_cuda) -o "$(bench_dir)/cuda_fused" bench/heat.cu
	$(bench_cuda) -fmad=false -DCENTER_WEIGHT=6.5 -o "$(bench_dir)/cuda_bad" bench/heat.cu
	$(bench_cuda) -fmad=false -Xptxas -v -cubin -o "$(bench_dir)/cuda_sep.cubin" bench/heat.cu 2> "$(bench_dir)/cuda_sep.ptxas"
	$(bench_cuda) -Xptxas -v -cubin -o "$(bench_dir)/cuda_fused.cubin" bench/heat.cu 2> "$(bench_dir)/cuda_fused.ptxas"
	$(bench_cuda) -fmad=false -ptx -o "$(bench_dir)/cuda_sep.ptx" bench/heat.cu
	$(bench_cuda) -ptx -o "$(bench_dir)/cuda_fused.ptx" bench/heat.cu
	set -e; for b in blood bloodgpu cuda_sep cuda_fused; do cuobjdump --dump-sass "$(bench_dir)/$$b.cubin" > "$(bench_dir)/$$b.sass"; done
	set -e; for p in gen stats; do "$(OMC)" --target "$(host)" --out "$(bench_dir)/$$p" < bench/$$p.om; chmod +x "$(bench_dir)/$$p"; done

# Correctness and controls only. No timing.
bench-check: bench-build
	bench/run.sh check "$(bench_dir)"

bench-sanitize: bench-check
	bench/run.sh sanitize "$(bench_dir)"

bench: bench-check
	bench/run.sh facts "$(bench_dir)" > "$(bench_dir)/facts.txt"
	bench/run.sh time "$(bench_dir)"
	cat "$(bench_dir)/facts.txt"
