# SPDX-License-Identifier: MIT
# Every check of every part, with one exit status. Needs a built TOOLCHAIN, OMC and a GPU.
#   make -C gpu -j5 verify OMC="$OMC"
# Parts run side by side, so each one builds in its own copy of the sources: two Blood
# builds in one directory cancel each other. Timing (the `bench` target) is not included.

verify_parts := compiler-test guarded-check \
  check.sm_90a atomics-check.sm_90a primitives-check.sm_90a \
  test $(sanitizers) \
  atomics-test $(atomic_sanitizers) \
  primitives-test primitives-memcheck primitives-racecheck primitives-synccheck \
  euler-test euler-memcheck euler-racecheck euler-synccheck euler-large \
  bench-check bench-sanitize
verify_goals := $(addprefix verify.,$(verify_parts))

.PHONY: verify verify-start $(verify_goals)

verify-start:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	journalctl -k -n 1 --show-cursor | sed -n 's/^-- cursor: //p' > "$(run)/xid.cursor"
	test -s "$(run)/xid.cursor"

$(verify_goals): verify.%: | verify-start
	@mkdir -p "$(run)/$*/src"
	@tar --exclude=./build -cf - . | tar -xf - -C "$(run)/$*/src"
	@if env -u MAKEFLAGS -u MFLAGS $(MAKE) -C "$(run)/$*/src" $(basename $*) \
	  ARCH="$(or $(patsubst .%,%,$(suffix $*)),$(ARCH))" TOOLCHAIN="$(tc)" BLOOD="$(BLOOD)" OMC="$(OMC)" \
	  OUT="$(run)/$*/out" BENCH_DIR="$(run)/$*/out" EULER_OUT="$(run)/$*/out" > "$(run)/$*.log" 2>&1; \
	then echo "PASS $*"; \
	else echo "FAIL $*, see $(run)/$*.log"; tail -n 5 "$(run)/$*.log"; exit 1; fi

# The kernel log covers the whole run, so a fault in any other GPU program also counts.
verify: $(verify_goals)
	@journalctl -k --after-cursor="$$(cat "$(run)/xid.cursor")" > "$(run)/kernel.log"; \
	n=$$(grep -c Xid "$(run)/kernel.log"); echo "XID_DELTA=$$n"; \
	test "$$n" -eq 0 || { grep Xid "$(run)/kernel.log"; exit 1; }
	@echo "PASS verify: $(words $(verify_parts)) parts. Logs in $(run)"
