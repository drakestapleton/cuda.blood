# SPDX-License-Identifier: MIT
# Checks for gpu/bloodgpu through the program in gpu/primitives. Use with the
# main Makefile, which includes this file: make -C gpu primitives-test
# The histogram needs a BLOOD compiler that has std.gpu.atomic_add_g_u64.

# Order of the files in one process, so the Workspace is reused both growing
# and shrinking. C has 16,777,217 elements and is left out of the sanitizers
# and the controls.
prim_small := 9 1 8 2 3 7 4 5 6 A B
prim_cases := 9 1 8 C 2 3 7 4 5 6 A B
prim_trees := reduce_sum reduce_max reduce_min dot_product arg_elements arg_partials scan_block
prim_kernels := $(prim_trees) scan_offsets histogram
prim_controls := scan-offset last-index plain-add nan-bits reallocate range-refusal
prim_sanitizers := primitives-memcheck primitives-racecheck primitives-synccheck
prim_gpu := sh "$(CURDIR)/mk/gpu-run.sh"

# New NVIDIA Xid lines in the kernel log between the two steps fail the run.
xid_start = journalctl -k -n 1 --show-cursor > "$(run)/start.log" && \
	sed -n 's/^-- cursor: //p' "$(run)/start.log" > "$(run)/xid.cursor" && test -s "$(run)/xid.cursor"
xid_end = cursor=$$(cat "$(run)/xid.cursor") && test -n "$$cursor" && \
	journalctl -k --after-cursor="$$cursor" > "$(run)/kernel.log" && \
	{ delta=$$(grep -c 'Xid' "$(run)/kernel.log") || test $$? -eq 1 || exit 1; \
	  echo "XID_DELTA=$$delta"; test "$$delta" -eq 0 || { grep Xid "$(run)/kernel.log" >&2; exit 1; }; }

.PHONY: primitives-build primitives-check primitives-test primitives-controls $(prim_sanitizers)

primitives-build:
	mkdir -p "$(dir $(run))"
	mkdir "$(run)"
	cd bloodgpu && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd primitives && "$(BLOOD)" check . && "$(BLOOD)" lint .
	cd bloodgpu && "$(BLOOD)" build bloodgpu --emit=ptx --gpu-arch="$(ARCH)" -o "$(run)/bloodgpu.ptx"
	cd bloodgpu && "$(BLOOD)" build bloodgpu --emit=cubin --gpu-arch="$(ARCH)" -o "$(run)/bloodgpu.cubin"
	cd primitives && BLOOD_NVPTX_DUMP_PTX="$(run)/embedded.ptx" "$(BLOOD)" build primitives.main -o "$(run)/primitives"
	cuobjdump --dump-sass "$(run)/bloodgpu.cubin" > "$(run)/bloodgpu.sass"
	test -n "$(host)"
	"$(OMC)" --target "$(host)" --out "$(run)/oracle" < primitives/oracle.om
	chmod +x "$(run)/oracle"
	set -e; cd "$(run)"; for i in $(prim_cases); do ./oracle $$i > $$i.in 3> $$i.ref; done
	cd "$(run)" && cat $(addsuffix .ref,$(prim_cases)) > expected.bin
	cd "$(run)" && cat $(addsuffix .ref,$(prim_small)) > expected.small.bin

# Host only: generated code for the requested architecture and input refusals.
primitives-check: primitives-build
	grep -E 'code for $(ARCH)$$' "$(run)/bloodgpu.sass"
	set -e; for ptx in "$(run)/bloodgpu.ptx" "$(run)/embedded.ptx"; do \
	  if grep -E '(fma|mad)[.].*f64|[.]f32' "$$ptx"; then exit 1; fi; \
	  for name in $(prim_kernels); do \
	    grep -Fq ".entry $$name(" "$$ptx"; \
	    sed -n "/[.]entry $$name(/,/^}/p" "$$ptx" > "$(run)/$$name.$${ptx##*/}"; \
	  done; \
	  for name in $(prim_trees); do \
	    entry="$(run)/$$name.$${ptx##*/}"; \
	    for op in ld.global st.global ld.shared st.shared; do \
	      grep -Eq "$$op[.][fbu](32|64)" "$$entry"; \
	    done; \
	    grep -Fq 'bar.sync' "$$entry"; \
	    case $$name in \
	      reduce_max|reduce_min|arg_*) grep -Eq 'setp[.][a-z]+[.]f64' "$$entry" ;; \
	      *) grep -Fq 'add.rn.f64' "$$entry" ;; \
	    esac; \
	  done; \
	  grep -Fq 'mul.rn.f64' "$(run)/dot_product.$${ptx##*/}"; \
	  grep -Fq 'add.rn.f64' "$(run)/scan_offsets.$${ptx##*/}"; \
	  for op in sub.rn.f64 div.rn.f64 mul.rn.f64; do grep -Fq "$$op" "$(run)/histogram.$${ptx##*/}"; done; \
	  grep -Eq '(atom|red)([.][a-z]+)*[.]add[.]u64' "$(run)/histogram.$${ptx##*/}"; \
	done
	set -e; for name in $(prim_kernels); do \
	  grep -Fq "Function : $$name" "$(run)/bloodgpu.sass"; \
	  sed -n "/Function : $$name$$/,/Function : /p" "$(run)/bloodgpu.sass" > "$(run)/$$name.sass"; \
	done
	set -e; for name in $(prim_trees); do \
	  for op in LDS STS BAR.SYNC; do grep -Fq "$$op" "$(run)/$$name.sass"; done; \
	done
	grep -Fq DADD "$(run)/reduce_sum.sass"
	grep -Fq DMUL "$(run)/dot_product.sass"
	grep -Eq '(ATOM|RED)[A-Z]*([.][A-Z0-9]+)*[.]ADD([.][A-Z0-9]+)*[.]64' "$(run)/histogram.sass"
	cd "$(run)" && ! ./primitives > usage.out 2> usage.log && test ! -s usage.out
	grep -F 'usage: primitives' "$(run)/usage.log"
	cd "$(run)" && ! ./primitives /dev/null > empty.out 2> empty.log && test ! -s empty.out
	grep -F 'missing array header' "$(run)/empty.log"
	head -c 32 "$(run)/3.in" > "$(run)/truncated"
	head -c 24 /dev/zero > "$(run)/zero"
	set -e; cd "$(run)"; for f in truncated zero; do \
	  if ./primitives $$f > $$f.out 2> $$f.log; then exit 1; fi; test ! -s $$f.out; \
	  grep -F 'invalid array length or bin count' $$f.log; \
	done
	@echo "primitives host checks passed for $(ARCH). Artifacts in $(run)"

# Needs a CUDA device. A driver error, launch failure or mismatch is fatal.
primitives-test: primitives-check
	$(xid_start)
	cd "$(run)" && $(prim_gpu) test.log ./primitives $(addsuffix .in,$(prim_cases)) > actual.bin || { cat test.log; exit 1; }
	cat "$(run)/test.log"
	cmp "$(run)/expected.bin" "$(run)/actual.bin"
	cd "$(run)" && $(prim_gpu) refusals.log ./primitives --refusals || { cat refusals.log; exit 1; }
	cat "$(run)/refusals.log"
	$(MAKE) --no-print-directory primitives-controls OUT="$(run)"
	$(xid_end)
	sha256sum "$(run)/primitives" "$(run)/bloodgpu.cubin" "$(run)/expected.bin" "$(run)/actual.bin"
	@echo "FULL_WORKLOAD_GPU_PASS primitives: every result matched the reference bit for bit and every control failed."

# Each control breaks one rule in a copy of the sources. The copy must differ
# from the original and must build, and then the named check must fail. A
# control directory is made once per run directory.
control_file.scan-offset := bloodgpu/scan.blood
control_sed.scan-offset := s/settled(sums\[block - 1\] + out\[at\])/settled(sums[if block > 1 { block - 2 } else { 0 }] + out[at])/
control_file.last-index := bloodgpu/extremum.blood
control_sed.last-index := s/if b == a { return bi < ai }/if b == a { return bi > ai }/
control_file.plain-add := bloodgpu/histogram.blood
control_sed.plain-add := s/let _ = std.gpu.atomic_add_g_u64(slot, 1)/std.gpu.st_g_u64(slot, std.gpu.ld_g_u64(slot) + 1)/
control_file.nan-bits := bloodgpu/buffers.blood
control_sed.nan-bits := s/if v != v { std.f64.from_bits(0x7ff8_0000_0000_0000u64) } else { v }/v/
control_file.reallocate := bloodgpu/buffers.blood
control_sed.reallocate := s/} else if pool\[at\].len < len {/} else if pool[at].len >= 1 {/
control_file.range-refusal := bloodgpu/histogram.blood
control_sed.range-refusal := s/if !(lo < hi)/if !(lo <= hi)/

# For a control with a message, the run must fail with it. Otherwise the output
# of the first round must have the expected size and different bytes.
control_says.reallocate := a repeated call allocated device memory
control_says.range-refusal := ACCEPTED lo equal to hi
control_args.range-refusal := --refusals

primitives-controls: $(addprefix primitives-control-,$(prim_controls))

primitives-control-%:
	mkdir "$(run)/control-$*"
	cp -R workspace.blood bloodgpu grid primitives "$(run)/control-$*/"
	sed -i '$(control_sed.$*)' "$(run)/control-$*/$(control_file.$*)"
	cmp -s "$(control_file.$*)" "$(run)/control-$*/$(control_file.$*)"; test $$? -eq 1
	cd "$(run)/control-$*/primitives" && "$(BLOOD)" build primitives.main -o "$(run)/control-$*/broken" > "$(run)/control-$*/build.log" 2>&1
	cd "$(run)" && if $(prim_gpu) control-$*/run.log ./control-$*/broken $(or $(control_args.$*),$(addsuffix .in,$(prim_small))) \
	  > control-$*/out.bin; then status=0; else status=1; fi; \
	if test -n '$(control_says.$*)'; then \
	  test $$status -eq 1 && grep -F '$(control_says.$*)' control-$*/run.log; \
	else \
	  if test $$status -ne 0; then grep -Fq 'a repeated call changed the result' control-$*/run.log || exit 1; fi; \
	  test -s expected.small.bin && test "$$(wc -c < control-$*/out.bin)" -eq "$$(wc -c < expected.small.bin)" || exit 1; \
	  cmp -s expected.small.bin control-$*/out.bin; test $$? -eq 1; \
	fi
	@echo "control $*: caught"

primitives-memcheck: prim_tool := memcheck
primitives-memcheck: prim_options := --leak-check full
primitives-racecheck: prim_tool := racecheck
primitives-synccheck: prim_tool := synccheck
$(prim_sanitizers): primitives-check
	$(xid_start)
	cd "$(run)" && $(prim_gpu) $(prim_tool).err compute-sanitizer --tool $(prim_tool) $(prim_options) --error-exitcode 93 \
	  --log-file $(prim_tool).log ./primitives $(addsuffix .in,$(prim_small)) > $(prim_tool).bin || { cat $(prim_tool).err; exit 1; }
	cmp "$(run)/expected.small.bin" "$(run)/$(prim_tool).bin"
	cd "$(run)" && $(prim_gpu) $(prim_tool).err compute-sanitizer --tool $(prim_tool) $(prim_options) --error-exitcode 93 \
	  --log-file refusals.$(prim_tool).log ./primitives --refusals || { cat $(prim_tool).err; exit 1; }
	set -e; for log in "$(run)/$(prim_tool).log" "$(run)/refusals.$(prim_tool).log"; do \
	  case $(prim_tool) in \
	    memcheck) grep -F 'ERROR SUMMARY: 0 errors' "$$log" ;; \
	    racecheck) grep -F 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$$log" ;; \
	    *) grep -F 'ERROR SUMMARY: 0 errors' "$$log" ;; \
	  esac; \
	done
	if test $(prim_tool) = memcheck; then set -e; for log in "$(run)/memcheck.log" "$(run)/refusals.memcheck.log"; do grep -F 'LEAK SUMMARY: 0 bytes leaked' "$$log"; done; fi
	$(xid_end)
	sha256sum "$(run)/$(prim_tool).log" "$(run)/refusals.$(prim_tool).log"
	@echo "$@ passed"
