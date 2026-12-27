PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src:$(PYTHONPATH)
EXP ?=
ARGS ?=

.PHONY: help setup setup-colab data run train smoke sample site test clean

help:
	@echo "Targets:"
	@echo "  make setup             Create local .venv (Python 3.12 via uv) and install editable"
	@echo "  make setup-colab       Install editable on Colab without touching preinstalled torch"
	@echo "  make data              Prepare tokenized dataset     (ARGS=...)"
	@echo "  make run EXP=<file>    Run an experiment recipe      (ARGS=...)"
	@echo "  make train             Run training directly         (ARGS=...)"
	@echo "  make smoke             Quick sanity-check run        (ARGS=...)"
	@echo "  make sample            Generate text from checkpoint (ARGS=...)"
	@echo "  make site              Build static experiment site into site/dist/"
	@echo "  make test              Run tests"
	@echo "  make clean             Remove python caches"

setup:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e .

setup-colab:
	pip install -q tiktoken datasets
	pip install -q --no-deps -e .

data:
	$(PYTHON) -m ai_playground.data $(ARGS)

run:
	@test -n "$(EXP)" || (echo "Usage: make run EXP=experiments/<name>.py" && exit 1)
	$(PYTHON) $(EXP) $(ARGS)

train:
	$(PYTHON) -m ai_playground.train $(ARGS)

smoke:
	$(PYTHON) -m ai_playground.train --smoke $(ARGS)

sample:
	$(PYTHON) -m ai_playground.sample $(ARGS)

site:
	$(PYTHON) site/build.py

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	find src experiments tests -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
