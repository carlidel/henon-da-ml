# Report builds. Run from the repository root with `make -C report <target>`.
#
#   make ITER=<name>                        build iterations/<name>/main.pdf
#   make all                                build every iteration (not _skeleton)
#   make template                           build the bare template (iterations/_skeleton)
#   make new ITER=<name> [RESULTS=../results/<preset>]
#                                           create an iteration (and fill its tables)
#   make tables ITER=<name> RESULTS=../results/<preset> [BENCH=../results/stage0/bench.json]
#                                           regenerate the generated inputs of an iteration
#   make figures ITER=<name> RESULTS=../results/<preset> [BENCH=...]
#                                           render the figures of an iteration
#   make clean                              remove LaTeX build files

PYTHON  ?= python3
LATEXMK ?= latexmk -pdf -interaction=nonstopmode -halt-on-error
ITERS   := $(filter-out _skeleton,$(notdir $(wildcard iterations/*)))

.PHONY: default all template new tables figures clean

default:
ifdef ITER
	cd iterations/$(ITER) && $(LATEXMK) main.tex
else
	@echo "usage: make ITER=<name> | all | template | new ITER=<name> [RESULTS=...] | tables ITER=<name> RESULTS=... | clean"
endif

all:
	@for it in $(ITERS); do (cd iterations/$$it && $(LATEXMK) main.tex) || exit 1; done

template:
	cd iterations/_skeleton && $(LATEXMK) main.tex

new:
	@test -n "$(ITER)" || (echo "ITER=<name> is required" && exit 1)
	@test ! -e iterations/$(ITER) || (echo "iterations/$(ITER) already exists" && exit 1)
	cp -r iterations/_skeleton iterations/$(ITER)
	@if [ -n "$(RESULTS)" ]; then $(PYTHON) tools/results_to_tex.py $(RESULTS) iterations/$(ITER) \
	    $(if $(BENCH),--bench $(BENCH)); fi
	@echo "created iterations/$(ITER): edit iteration.tex, add figures/, then make ITER=$(ITER)"

tables:
	@test -n "$(ITER)" -a -n "$(RESULTS)" || (echo "ITER=<name> RESULTS=<results dir> are required" && exit 1)
	$(PYTHON) tools/results_to_tex.py $(RESULTS) iterations/$(ITER) $(if $(BENCH),--bench $(BENCH))

figures:
	@test -n "$(ITER)" -a -n "$(RESULTS)" || (echo "ITER=<name> RESULTS=<results dir> are required" && exit 1)
	$(PYTHON) tools/make_figures.py $(RESULTS) iterations/$(ITER) $(if $(BENCH),--bench $(BENCH))

clean:
	@for d in iterations/*; do (cd $$d && latexmk -C main.tex >/dev/null 2>&1; rm -f main.cit); done
