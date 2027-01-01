# SPDX-License-Identifier: MIT
# Use an existing seed and source archive. No downloads or installation.
PR := 324484f4f9f714a41b69c97c3ae98d7ad7ae6d0f
PR_SHA256 := 7ca3d0b745c1a051de6957367542563651d4760ab7d19a6bc85ec94c73e2e53f
ARCH ?= sm_121
TOOLCHAIN ?= $(CURDIR)/build/toolchain
BLOOD ?= $(tc)/blood
OMC ?= omc
OUT ?= $(CURDIR)/build/$(ARCH)-$(shell date -u +%Y%m%dT%H%M%S%NZ)
run := $(abspath $(OUT))
tc := $(abspath $(TOOLCHAIN))
host.aarch64 := a64linux
host.x86_64 := x86linux
host := $(host.$(shell uname -m))
export BLOOD_PTX ?= 83
export BLOOD_GPU_ARCH := $(ARCH)

.PHONY: check bootstrap compiler-test build fixtures test memcheck

# Host-only. Check the PTX used for embedding as well as the standalone image.
check: fixtures
	grep -E 'code for $(ARCH)$$' "$(run)/grid.sass"
	# The two compiler entry points can emit functions in different orders.
	set -e; for ptx in "$(run)/grid.ptx" "$(run)/embedded.ptx"; do \
	  for name in daxpy heat_step limit_slopes; do \
	    grep -Fq ".entry $$name(" "$$ptx"; \
	    grep -Fq "Function : $$name" "$(run)/grid.sass"; \
	  done; \
	  for op in ld.global st.global mul.rn add.rn div.rn; do \
	    grep -Fq "$$op.f64" "$$ptx"; \
	  done; \
	  if grep -E '(fma|mad)[.].*f64|[.]f32' "$$ptx"; then exit 1; fi; \
	done
	head -c 32 "$(run)/1.in" > "$(run)/truncated"
	! "$(run)/grid" "$(run)/truncated" > "$(run)/bad.out" 2> "$(run)/bad.log"
	grep -F 'invalid grid shape or field length' "$(run)/bad.log"
	test ! -s "$(run)/bad.out"
	! "$(run)/grid" /dev/null > "$(run)/empty.out" 2> "$(run)/empty.log"
	grep -F 'missing grid header' "$(run)/empty.log"
	test ! -s "$(run)/empty.out"
	@echo "Host checks passed. Artifacts in $(run)"

# Stage the PR's bootstrap closure in a fresh directory. Never edit a Blood checkout.
bootstrap:
	test -f "$(ARCHIVE)" && test -x "$(SEED)"
	printf '%s  %s\n' "$(PR_SHA256)" "$(ARCHIVE)" | sha256sum -c -
	mkdir -p "$(dir $(tc))"
	mkdir "$(tc)"
	mkdir "$(tc)/ws" "$(tc)/std-store"
	tar --no-same-owner --no-same-permissions --strip-components=1 -xzf "$(ARCHIVE)" -C "$(tc)/ws" \
	  $(addprefix blood-$(PR)/,package.blood std compiler pkg/binfmt pkg/core pkg/diff pkg/verify)
	printf '%s\n' 'Workspace { members: ["std", "compiler", "pkg/binfmt", "pkg/core", "pkg/diff", "pkg/verify"] }' > "$(tc)/ws/workspace.blood"
	patch --batch --fuzz=0 -d "$(tc)/ws" -p1 < sm121.patch
	cd "$(tc)/ws" && SOURCE_DATE_EPOCH=0 "$(abspath $(SEED))" build --db "$(tc)/db" blood.drive.main -o "$(tc)/blood"
	cd "$(tc)/ws" && "$(tc)/blood" build --std-store "$(tc)/std-store"

compiler-test:
	cd "$(tc)/ws" && "$(tc)/blood" test std/gpu_tests.blood \
	  compiler/codec/tests/codec_function_tests.blood compiler/llvm/nvptx_tests.blood

build:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	cd grid && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd grid && "$(BLOOD)" build grid --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/grid.ptx"
	cd grid && "$(BLOOD)" build grid --emit=cubin --gpu-arch="$(ARCH)" -o "$(run)/grid.cubin"
	cd grid && BLOOD_NVPTX_DUMP_PTX="$(run)/embedded.ptx" "$(BLOOD)" build grid.main -o "$(run)/grid"
	cuobjdump --dump-sass "$(run)/grid.cubin" > "$(run)/grid.sass"

fixtures: build
	test -n "$(host)"
	"$(OMC)" --target "$(host)" --out "$(run)/oracle" < oracle.om
	chmod +x "$(run)/oracle"
	for i in 1 2 3 4; do \
	  "$(run)/oracle" $$i > "$(run)/$$i.in" 3> "$(run)/$$i.ref" || exit 1; \
	done
	# Cases 3 and 4 differ only in the precision of the scalar.
	cmp -s -n 8 "$(run)/3.ref" "$(run)/4.ref"; test $$? -eq 1
	cd "$(run)" && cat 1.ref 2.ref 3.ref 4.ref > expected.bin

# This target requires a physical CUDA device. A driver or launch error is fatal.
test: check
	cd "$(run)" && $(runner) ./grid 1.in 2.in 3.in 4.in > actual.bin
	cmp "$(run)/expected.bin" "$(run)/actual.bin"
	@echo "All GPU fields matched bit for bit and the precision control differed."

memcheck: runner = compute-sanitizer --tool memcheck --leak-check full --error-exitcode 93 --log-file memcheck.log
memcheck: test
	grep -F 'LEAK SUMMARY: 0 bytes leaked' "$(run)/memcheck.log"
	grep -F 'ERROR SUMMARY: 0 errors' "$(run)/memcheck.log"
