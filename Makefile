# Convenience wrapper around run_tests.py
#
#   make test                 # run the whole suite
#   make test ARGS="-f Hopper" # pass args through to the harness
#   make ampere | hopper | blackwell | rubin
#   make list                 # list discovered tests (no toolkit needed)
#   make list-arch            # show architectures the toolkit supports
#   make clean

PYTHON ?= python3
ARGS   ?=

.PHONY: test list list-arch ampere hopper blackwell rubin clean help

test:
	$(PYTHON) run_tests.py $(ARGS)

list:
	$(PYTHON) run_tests.py --list $(ARGS)

list-arch:
	$(PYTHON) run_tests.py --list-arch

ampere:
	$(PYTHON) run_tests.py -f Ampere $(ARGS)

hopper:
	$(PYTHON) run_tests.py -f Hopper $(ARGS)

blackwell:
	$(PYTHON) run_tests.py -f Blackwell $(ARGS)

rubin:
	$(PYTHON) run_tests.py -f Rubin $(ARGS)

clean:
	rm -rf build

help:
	@sed -n '1,16p' Makefile
