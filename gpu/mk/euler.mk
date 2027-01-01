# SPDX-License-Identifier: MIT
# 3D Euler solver. Until the main Makefile includes this file:
#   make -C gpu -f Makefile -f mk/euler.mk euler-test BLOOD=... OMC=...
EULER_OUT ?= $(CURDIR)/build/euler-$(ARCH)-$(shell date -u +%Y%m%dT%H%M%S%NZ)
EULER_RUN = ARCH="$(ARCH)" BLOOD="$(BLOOD)" OMC="$(OMC)" HOST_TARGET="$(host)" sh euler/test.sh

.PHONY: euler-check euler-test euler-memcheck euler-racecheck euler-synccheck euler-large

# Host only: code generation for ARCH and sm_90a, PTX checks and refusals.
euler-check:
	$(EULER_RUN) check "$(abspath $(EULER_OUT))"

# These open a physical CUDA device.
euler-test:
	$(EULER_RUN) test "$(abspath $(EULER_OUT))"

euler-memcheck:
	$(EULER_RUN) memcheck "$(abspath $(EULER_OUT))"

euler-racecheck:
	$(EULER_RUN) racecheck "$(abspath $(EULER_OUT))"

euler-synccheck:
	$(EULER_RUN) synccheck "$(abspath $(EULER_OUT))"

# 256 cubed against the reference. Needs about 2 GB of device memory, 5 GB of
# host memory and 1.4 GB of disk.
euler-large:
	$(EULER_RUN) large "$(abspath $(EULER_OUT))"
