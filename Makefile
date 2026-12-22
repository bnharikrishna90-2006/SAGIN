PYTHON ?= python3

.PHONY: install install-dev test verify demo experiments figures all clean

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest

verify:
	PYTHONPATH=src $(PYTHON) scripts/verify_worked_calculations.py

demo:
	PYTHONPATH=src $(PYTHON) scripts/run_demo.py

experiments:
	PYTHONPATH=src $(PYTHON) scripts/run_experiments.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/generate_figures.py

all: test verify demo experiments figures

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
