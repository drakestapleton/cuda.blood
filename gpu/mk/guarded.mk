# SPDX-License-Identifier: MIT
# Host only. Checks that branch.patch keeps a division inside the branch that guards it:
#   make -C gpu guarded-check TOOLCHAIN=<dir>
# Each kernel has one branch for its bounds check. A kept branch adds a second one, and a
# lost one becomes a select. The control compiles the same LLVM IR with Clang's own defaults
# and must lose both branches, otherwise this check proves nothing.
CLANG := $(or $(BLOOD_CC),clang)
guarded_flags := -O3 -ffp-contract=off --target=nvptx64-nvidia-cuda -march=sm_90 \
  -Xclang -target-feature -Xclang +ptx83 -S

.PHONY: guarded-check

guarded-check:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	cd guarded && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd guarded && BLOOD_NVPTX_DUMP_LL="$(run)/guarded.ll" \
	  "$(BLOOD)" build guarded --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/guarded.ptx"
	"$(CLANG)" $(guarded_flags) -o "$(run)/control.ptx" "$(run)/guarded.ll"
	@set -e; cd "$(run)"; \
	shape() { sed -n "/[.]entry $$2(/,/^}/p" "$$1" > "$$2.$$1"; \
	  echo "$$(grep -cE '[[:space:]]bra[[:space:]]' "$$2.$$1") $$(grep -c 'selp[.]f64' "$$2.$$1")"; }; \
	expect() { got=$$(shape "$$1" "$$2"); echo "$$1 $$2: branches, selects = $$got"; test "$$got" = "$$3"; }; \
	expect guarded.ptx divide_if "2 0"; expect guarded.ptx limit_if "2 0"; expect guarded.ptx add_if "1 1"; \
	expect control.ptx divide_if "1 1"; expect control.ptx limit_if "1 1"; expect control.ptx add_if "1 1"
	@echo "Guarded division checks passed. Artifacts in $(run)"
