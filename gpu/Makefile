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
# SHA-256 of the blood executable inside each official v0.0.26 Linux archive.
SEED_SHA256.a64linux := 8d0df82d3051b200ef1c2b041ec62920c60455dab84893e99ebab2fb51ef47a0
SEED_SHA256.x86linux := f6f1c44da629d35f7fc79dfb3fe16bbc4ed8aaeaba0877659229b579e2413f40
export BLOOD_PTX ?= 83
export BLOOD_GPU_ARCH := $(ARCH)

fields := 1 2 3 4
reductions := 5 6 7 8 9 A B
trees := reduce_sum reduce_max dot_product
# The reductions are kernels of the bloodgpu package. Blood writes one PTX file per
# package, so the embedded copy of the library is checked by primitives-check.
sanitizers := memcheck racecheck synccheck
gpu_run := sh "$(CURDIR)/mk/gpu-run.sh"

.PHONY: check bootstrap compiler-test build fixtures test $(sanitizers)

# Host-only. Check the PTX used for embedding as well as the standalone image.
check: fixtures
	grep -E 'code for $(ARCH)$$' "$(run)/grid.sass"
	grep -E 'code for $(ARCH)$$' "$(run)/bloodgpu.sass"
	# The two compiler entry points can emit functions in different orders.
	set -e; for ptx in "$(run)/grid.ptx" "$(run)/embedded.ptx"; do \
	  for name in daxpy heat_step limit_slopes; do \
	    grep -Fq ".entry $$name(" "$$ptx"; \
	    grep -Fq "Function : $$name" "$(run)/grid.sass"; \
	  done; \
	  for op in mul.rn add.rn div.rn; do \
	    grep -Fq "$$op.f64" "$$ptx"; \
	  done; \
	  if grep -E '(fma|mad)[.].*f64|[.]f32' "$$ptx"; then exit 1; fi; \
	done
	set -e; for ptx in "$(run)/bloodgpu.ptx"; do \
	  if grep -E '(fma|mad)[.].*f64|[.]f32' "$$ptx"; then exit 1; fi; \
	  for name in $(trees); do \
	    entry="$(run)/$$name.$${ptx##*/}"; \
	    sed -n "/[.]entry $$name(/,/^}/p" "$$ptx" > "$$entry"; \
	    for op in ld.global st.global ld.shared st.shared; do \
	      grep -Fq "$$op.f64" "$$entry" || grep -Fq "$$op.b64" "$$entry"; \
	    done; \
	    grep -Fq 'bar.sync' "$$entry"; \
	    case $$name in \
	      reduce_max) grep -Eq 'setp[.](gt|lt|ge|le)u?[.]f64' "$$entry" ;; \
	      *) grep -Fq 'add.rn.f64' "$$entry" ;; \
	    esac; \
	  done; \
	  grep -Fq 'mul.rn.f64' "$(run)/dot_product.$${ptx##*/}"; \
	done
	set -e; for name in $(trees); do \
	  entry="$(run)/$$name.sass"; \
	  sed -n "/Function : $$name$$/,/Function : /p" "$(run)/bloodgpu.sass" > "$$entry"; \
	  for op in LDS.64 STS.64 BAR.SYNC; do grep -Fq "$$op" "$$entry"; done; \
	  case $$name in \
	    reduce_max) grep -Eq 'DSETP[.](GT|LT|GE|LE)' "$$entry" ;; \
	    *) grep -Fq DADD "$$entry" ;; \
	  esac; \
	done
	grep -Fq DMUL "$(run)/dot_product.sass"
	head -c 32 "$(run)/1.in" > "$(run)/truncated"
	! "$(run)/grid" "$(run)/truncated" > "$(run)/bad.out" 2> "$(run)/bad.log"
	grep -F 'invalid grid shape or field length' "$(run)/bad.log"
	test ! -s "$(run)/bad.out"
	! "$(run)/grid" /dev/null > "$(run)/empty.out" 2> "$(run)/empty.log"
	grep -F 'missing grid header' "$(run)/empty.log"
	test ! -s "$(run)/empty.out"
	! "$(run)/grid" --reduce > "$(run)/missing.out" 2> "$(run)/missing.log"
	grep -F 'usage: grid [--reduce]' "$(run)/missing.log"
	test ! -s "$(run)/missing.out"
	! "$(run)/grid" --reduce "$(run)/truncated" > "$(run)/short.out" 2> "$(run)/short.log"
	grep -F 'invalid grid shape or field length' "$(run)/short.log"
	test ! -s "$(run)/short.out"
	head -c 32 /dev/zero > "$(run)/zero"
	! "$(run)/grid" --reduce "$(run)/zero" > "$(run)/zero.out" 2> "$(run)/zero.log"
	grep -F 'invalid grid shape or field length' "$(run)/zero.log"
	test ! -s "$(run)/zero.out"
	@echo "Host checks passed. Artifacts in $(run)"

# Stage the PR's bootstrap closure in a fresh directory. Never edit a Blood checkout.
bootstrap:
	test "$$(uname -s)" = Linux && test -n "$(SEED_SHA256.$(host))"
	test -f "$(ARCHIVE)" && test -f "$(SEED)" && test -x "$(SEED)"
	printf '%s  %s\n' "$(SEED_SHA256.$(host))" "$(SEED)" | sha256sum -c -
	printf '%s  %s\n' "$(PR_SHA256)" "$(ARCHIVE)" | sha256sum -c -
	mkdir -p "$(dir $(tc))"
	mkdir "$(tc)"
	mkdir "$(tc)/ws" "$(tc)/std-store"
	tar --no-same-owner --no-same-permissions --strip-components=1 -xzf "$(ARCHIVE)" -C "$(tc)/ws" \
	  $(addprefix blood-$(PR)/,package.blood std compiler pkg/binfmt pkg/core pkg/diff pkg/verify)
	printf '%s\n' 'Workspace { members: ["std", "compiler", "pkg/binfmt", "pkg/core", "pkg/diff", "pkg/verify"] }' > "$(tc)/ws/workspace.blood"
	patch --batch --forward --fuzz=0 -d "$(tc)/ws" -p1 < sm121.patch
	patch --batch --forward --fuzz=0 -d "$(tc)/ws" -p1 < atomics.patch
	patch --batch --forward --fuzz=0 -d "$(tc)/ws" -p1 < lookup.patch
	patch --batch --forward --fuzz=0 -d "$(tc)/ws" -p1 < branch.patch
	cd "$(tc)/ws" && SOURCE_DATE_EPOCH=0 "$(abspath $(SEED))" build --db "$(tc)/db" blood.drive.main -o "$(tc)/blood"
	cd "$(tc)/ws" && "$(tc)/blood" build --std-store "$(tc)/std-store"

.PHONY: require-blood oracle-check
require-blood:
	@test -f "$(BLOOD)" && test -x "$(BLOOD)" || { echo 'Missing patched Blood compiler: run bootstrap or set BLOOD to its absolute path.' >&2; exit 1; }

build atomics-build primitives-build guarded-check bench-build euler-check euler-test euler-memcheck euler-racecheck euler-synccheck euler-large: | require-blood

# CPU regression controls runnable without Blood, Clang or a CUDA installation.
oracle-check:
	test -n "$(host)"
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	set -e; for src in oracle atomics/oracle primitives/oracle euler/oracle bench/gen bench/stats; do \
	  exe="$(run)/$$(echo "$$src" | tr / -)"; \
	  "$(OMC)" --target "$(host)" --out "$$exe" < "$$src.om"; chmod +x "$$exe"; \
	done
	cd "$(run)" && ln -s bench-stats stats
	sh bench/run.sh stats "$(run)"
	set -e; cd "$(run)"; \
	  reject() { expected=$$1; shift; rc=0; "$$@" || rc=$$?; test "$$rc" -eq "$$expected"; }; \
	  for i in $(fields) $(reductions); do ./oracle $$i > $$i.in 3> $$i.ref; test -s $$i.ref; done; \
	  for i in $(prim_small); do ./primitives-oracle $$i > prim.$$i.in 3> prim.$$i.ref; test -s prim.$$i.ref; done; \
	  for i in $(atomic_cases); do ./atomics-oracle g $$i > amo.$$i.in; test -s amo.$$i.in; done; \
	  reject 64 ./atomics-oracle g 07; reject 64 ./atomics-oracle g 1a; \
	  reject 3 ./atomics-oracle c 00 < /dev/null; \
	  ./euler-oracle selfcheck; ./euler-oracle ref 4 1 1 1 1 100 0 > ball; \
	  ./euler-oracle valid < ball; ./euler-oracle perm 012 < ball 3< ball; \
	  reject 64 ./euler-oracle perm 000 < ball 3< ball; \
	  reject 64 ./euler-oracle ref 0 0 1 1 1 100 0; \
	  reject 64 ./euler-oracle ref 0 1 1 1 0 100 0; \
	  reject 64 ./euler-oracle ref 0 65536 65536 1 1 100 0; \
	  reject 64 ./euler-oracle ref 0 18446744073709551617 1 1 1 100 0; \
	  ./bench-gen heat 3 1 > heat; ./bench-gen near heat heat; \
	  reject 64 ./bench-gen heat 0 0; reject 64 ./bench-gen reduce 0; \
	  printf '\000\000\000\000\000\000\360\177' > inf; \
	  printf '\000\000\000\000\000\000\370\177' > nan; \
	  head -c 8 /dev/zero > zero; reject 1 ./bench-gen near inf zero; reject 1 ./bench-gen near zero nan
	@echo "CPU oracle checks passed. Artifacts in $(run)"

compiler-test:
	@test -d "$(tc)/ws" && test -x "$(tc)/blood" || { echo 'Missing compiler workspace: run bootstrap or set TOOLCHAIN.' >&2; exit 1; }
	cd "$(tc)/ws" && BLOOD_NO_VERDICT_CACHE=1 "$(tc)/blood" test std/gpu_tests.blood \
	  compiler/codec/tests/codec_function_tests.blood compiler/llvm/nvptx_tests.blood

build:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	cd grid && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd grid && "$(BLOOD)" build grid --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/grid.ptx"
	cd bloodgpu && "$(BLOOD)" build bloodgpu --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/bloodgpu.ptx"
	cd grid && "$(BLOOD)" build grid --emit=cubin --gpu-arch="$(ARCH)" -o "$(run)/grid.cubin"
	cd bloodgpu && "$(BLOOD)" build bloodgpu --emit=cubin --gpu-arch="$(ARCH)" -o "$(run)/bloodgpu.cubin"
	cd grid && BLOOD_NVPTX_DUMP_PTX="$(run)/embedded.ptx" "$(BLOOD)" build grid.main -o "$(run)/grid"
	cuobjdump --dump-sass "$(run)/grid.cubin" > "$(run)/grid.sass"
	cuobjdump --dump-sass "$(run)/bloodgpu.cubin" > "$(run)/bloodgpu.sass"

fixtures: build
	test -n "$(host)"
	sha256sum "$$(command -v "$(OMC)")"
	"$(OMC)" --target "$(host)" --out "$(run)/oracle" < oracle.om
	chmod +x "$(run)/oracle"
	for i in $(fields) $(reductions); do \
	  "$(run)/oracle" $$i > "$(run)/$$i.in" 3> "$(run)/$$i.ref" || exit 1; \
	done
	# Cases 3 and 4 differ only in the precision of the scalar.
	cmp -s -n 8 "$(run)/3.ref" "$(run)/4.ref"; test $$? -eq 1
	cd "$(run)" && for i in $(reductions); do test "$$(wc -c < "$$i.ref")" -eq 24 || exit 1; done
	# Narrowing the singleton input must change each scalar independently.
	cd "$(run)" && for off in 0 8 16; do \
	  cmp -s -i $$off -n 8 5.ref 6.ref; test $$? -eq 1 || exit 1; \
	done
	cd "$(run)" && cat $(addsuffix .ref,$(fields)) > expected.bin
	cd "$(run)" && cat $(addsuffix .ref,$(reductions)) > reduce.expected.bin

# This target requires a physical CUDA device. A driver or launch error is fatal.
memcheck: options := --leak-check full
$(sanitizers): runner = compute-sanitizer --tool $@ $(options) --error-exitcode 93 --log-file $(1)$@.log
test $(sanitizers): check
	cd "$(run)" && $(gpu_run) grid.err $(call runner) ./grid $(addsuffix .in,$(fields)) > actual.bin || { cat grid.err; exit 1; }
	cmp "$(run)/expected.bin" "$(run)/actual.bin"
	cd "$(run)" && $(gpu_run) reduce.err $(call runner,reduce.) ./grid --reduce $(addsuffix .in,$(reductions)) > reduce.actual.bin || { cat reduce.err; exit 1; }
	cmp "$(run)/reduce.expected.bin" "$(run)/reduce.actual.bin"
	@if test "$@" != test; then \
	  set -e; for log in "$(run)/$@.log" "$(run)/reduce.$@.log"; do \
	    if test "$@" = memcheck; then grep -F 'LEAK SUMMARY: 0 bytes leaked' "$$log"; fi; \
	    if test "$@" = racecheck; then grep -F 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$$log"; \
	    else grep -F 'ERROR SUMMARY: 0 errors' "$$log"; fi; \
	  done; \
	fi
	@echo "All GPU fields and reductions matched bit for bit and the precision controls differed."

# The parts of the library. Each file explains its own targets.
include mk/atomics.mk mk/primitives.mk mk/bench.mk
include mk/euler.mk mk/guarded.mk mk/verify.mk
