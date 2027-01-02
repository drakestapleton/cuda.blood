# SPDX-License-Identifier: MIT
# Native GPU atomics. The main Makefile includes this file:
#   make -C gpu <target> TOOLCHAIN=<dir> OMC=<omc>

# Case NN of oracle.om: tens digit 0 u32, 1 u64, 2 f64; units digit 0 add, 1 min, 2 max,
# 3 exchange, 4 compare-and-swap, 5 compare-and-swap loop, 6 unused results.
# 27 compares against -0.0. 28 and 29 are f64 min and max with the values dealt out again.
atomic_cases := 00 01 02 03 04 05 06 10 11 12 13 14 15 16 20 21 22 23 24 25 26 27 28 29
atomic_sanitizers := atomics-memcheck atomics-racecheck atomics-synccheck

.PHONY: atomics-bootstrap atomics-compiler-test atomics-build atomics-check atomics-test \
  $(atomic_sanitizers)

atomics-bootstrap: bootstrap
atomics-compiler-test: compiler-test

atomics-build:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	cd atomics && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd atomics && "$(BLOOD)" build atomics --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/atomics.ptx"
	cd atomics && "$(BLOOD)" build atomics --emit=cubin --gpu-arch="$(ARCH)" -o "$(run)/atomics.cubin"
	cd atomics && BLOOD_NVPTX_DUMP_PTX="$(run)/embedded.ptx" "$(BLOOD)" build atomics.main -o "$(run)/atomics"
	cuobjdump --dump-sass "$(run)/atomics.cubin" > "$(run)/atomics.sass"
	test -n "$(host)"
	"$(OMC)" --target "$(host)" --out "$(run)/oracle" < atomics/oracle.om
	chmod +x "$(run)/oracle"
	cd "$(run)" && for c in $(atomic_cases); do ./oracle g $$c > $$c.in || exit 1; done

# Host only. Generated code, and inputs that must be refused.
atomics-check: atomics-build
	grep -E 'code for $(ARCH)$$' "$(run)/atomics.sass"
	set -e; for ptx in "$(run)/atomics.ptx" "$(run)/embedded.ptx"; do \
	  for ty in u32 u64 f64; do \
	    entry="$(run)/amo_$$ty.$${ptx##*/}"; \
	    sed -n "/[.]entry amo_$$ty(/,/[.]entry amo_/p" "$$ptx" > "$$entry"; \
	    case $$ty in \
	      u32) ops="add.u32 min.u32 max.u32 exch.b32 cas.b32" ;; \
	      u64) ops="add.u64 min.u64 max.u64 exch.b64 cas.b64" ;; \
	      f64) ops="add.f64 exch.b64 cas.b64" ;; \
	    esac; \
	    for op in $$ops; do grep -Fq "atom.relaxed.gpu.global.$$op " "$$entry"; done; \
	  done; \
	  for op in 'setp.lt.s64 amo_p' 'setp.gt.s64 amo_p' 'ld.relaxed.gpu.global.b64 amo_old'; do \
	    grep -Fq "$$op" "$(run)/amo_f64.$${ptx##*/}"; \
	  done; \
	done
	set -e; for op in ADD MIN MAX EXCH CAS; do \
	  grep -Eq "ATOMG?[.]E[.]$$op[.].*STRONG[.]GPU" "$(run)/atomics.sass"; \
	done
	! "$(run)/atomics" > "$(run)/usage.out" 2> "$(run)/usage.log"
	grep -F 'usage: atomics' "$(run)/usage.log"
	# An empty or truncated result must not pass the checker.
	set -e; for c in 00 13 21; do \
	  status=0; "$(run)/oracle" c $$c < /dev/null > /dev/null 2>&1 || status=$$?; test $$status -eq 3; \
	done
	# Wrong value types and types without an atomic are compile errors.
	set -e; n=0; for bad in 'atomic_add_g_u32(p.addr, 1u64)' 'atomic_add_g_f64(p.addr, 1u64)' \
	  'atomic_add_g_u32(1u32, 1u32)' 'atomic_add_g_i32(p.addr, 1i32)'; do \
	  n=$$((n + 1)); dir="$(run)/refused-$$n"; mkdir "$$dir"; cp atomics/package.blood "$$dir/"; \
	  printf 'namespace atomics\n@kernel("k")\npub fn k(p: std.gpu.Ptr<u32>) {\n    let _ = std.gpu.%s\n}\npub fn main() {}\n' "$$bad" > "$$dir/main.blood"; \
	  if (cd "$$dir" && "$(BLOOD)" check .) > "$$dir/refused.log" 2>&1; then echo "accepted: $$bad"; exit 1; fi; \
	  grep -E 'atomic_add_g_|mismatch|expected' "$$dir/refused.log" > /dev/null; \
	  echo "refused: $$bad"; \
	done
	@echo "Host checks passed. Artifacts in $(run)"

# Run ./atomics under the launcher $(1). Other GPU users can leave the driver without the
# memory for a new context. Only that failure, which happens before anything has run, is
# tried again, at most 30 times, and every attempt is printed.
atomic_run = tries=0; until $(1) ./atomics $$args 2> gpu.stderr; do \
	  cat gpu.stderr >&2; tries=$$((tries + 1)); test $$tries -lt 30 || exit 1; \
	  grep -Eq 'cuDevicePrimaryCtxRetain failed with error 2([^0-9]|$$)' gpu.stderr || exit 1; \
	  sleep 10; \
	done; cat gpu.stderr >&2

# Physical CUDA device. Every case with the atomic instructions must pass; the same cases
# with plain loads and stores, and with a wrong atomic, must every one be rejected.
atomics-test: atomics-check
	set -e; cd "$(run)"; \
	args=""; for mode in atomic plain wrong; do \
	  for c in $(atomic_cases); do args="$$args $$mode $$c.in $$mode.$$c.out"; done; \
	done; \
	$(call atomic_run,timeout 900); \
	for c in $(atomic_cases); do \
	  printf 'atomic %s: ' $$c; ./oracle c $$c < atomic.$$c.out; \
	  for mode in plain wrong; do \
	    status=0; ./oracle c $$c < $$mode.$$c.out > /dev/null 2> $$mode.$$c.log || status=$$?; \
	    test $$status -eq 1 || { echo "control $$mode $$c not rejected (status $$status)"; exit 1; }; \
	    printf 'control %s %s rejected: ' $$mode $$c; cat $$mode.$$c.log; \
	  done; \
	done
	@echo "All atomic cases accepted and all controls rejected."

atomics-memcheck: options := --leak-check full
$(atomic_sanitizers): atomics-check
	set -e; cd "$(run)"; \
	args=""; for c in $(atomic_cases); do args="$$args atomic $$c.in $$c.out"; done; \
	$(call atomic_run,compute-sanitizer --tool $(subst atomics-,,$@) $(options) --error-exitcode 93 --log-file $@.log); \
	for c in $(atomic_cases); do printf '%s: ' $$c; ./oracle c $$c < $$c.out; done
	set -e; log="$(run)/$@.log"; cat "$$log"; \
	case $@ in \
	  atomics-memcheck) grep -F 'LEAK SUMMARY: 0 bytes leaked' "$$log"; grep -F 'ERROR SUMMARY: 0 errors' "$$log" ;; \
	  atomics-racecheck) grep -F 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$$log" ;; \
	  *) grep -F 'ERROR SUMMARY: 0 errors' "$$log" ;; \
	esac
