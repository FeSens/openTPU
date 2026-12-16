ROOT := $(abspath ../..)
OUT ?= $(ROOT)/build/vivado_v80
AMR ?= $(HOME)/workspace/amr/build_v80/amr_vivado_designs/alveo_v80/platforms/v80_base
AMR_PROJECT ?= $(if $(wildcard $(AMR)/project/v80_base.runs/impl_1/v80_base_wrapper.ncr),$(AMR)/project)
PYTHON ?= python3
VIVADO ?= vivado
JOBS ?= 6

.PHONY: bd synth impl
bd synth impl:
	PYTHONPATH="$(ROOT)" $(PYTHON) scripts/prepare.py "$(OUT)"
	cd "$(OUT)" && $(VIVADO) -mode batch -source "$(CURDIR)/vivado/build.tcl" -tclargs "$(OUT)" "$(AMR)" "$@" "$(JOBS)" "$(AMR_PROJECT)" "$(PYTHON)"

.PHONY: core
core:
	PYTHONPATH="$(ROOT)" $(PYTHON) scripts/prepare.py "$(OUT)/core"
	cd "$(OUT)/core" && $(VIVADO) -mode batch -source "$(CURDIR)/vivado/core.tcl" -tclargs "$(OUT)/core"
