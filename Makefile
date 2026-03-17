# Virtual environment paths
VENV_BIN = venv/bin
PYTHON = $(VENV_BIN)/python
PIP = $(VENV_BIN)/pip
PYTEST = $(VENV_BIN)/pytest
BLACK = $(VENV_BIN)/black
ISORT = $(VENV_BIN)/isort
MYPY = $(VENV_BIN)/mypy
PYLINT = $(VENV_BIN)/pylint
FLAKE8 = $(VENV_BIN)/flake8

.PHONY: help venv dev install test lint format clean

help:
	@echo "Comandi disponibili:"
	@echo "  make venv      - Crea il virtual environment con Python 3.11"
	@echo "  make dev       - Installa progetto + tutti i tool di sviluppo"
	@echo "  make install   - Installa solo il progetto (minimale)"
	@echo "  make test      - Esegue tutti i test con coverage"
	@echo "  make lint      - Esegue tutti i controlli di qualità"
	@echo "  make format    - Formatta il codice con black e isort"
	@echo "  make clean     - Rimuove file temporanei e cache"

venv:
	@command -v python3.11 >/dev/null 2>&1 || { \
		echo "Error: Python 3.11 not found. Install: sudo apt install python3.11 python3.11-venv"; \
		exit 1; \
	}
	python3.11 -m venv venv
	$(PIP) install --upgrade pip setuptools wheel
	@echo "Virtual environment created. Run 'make dev' to install dependencies."

install:
	$(PIP) install -e .

dev:
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST)

lint:
	@echo "Eseguo pylint..."
	$(PYLINT) src/ tests/
	@echo "Eseguo mypy..."
	$(MYPY) src/ tests/
	@echo "Eseguo black..."
	$(BLACK) --check --diff src/ tests/
	@echo "Eseguo isort..."
	$(ISORT) --check-only --diff src/ tests/
	@echo "Eseguo flake8..."
	$(FLAKE8) src/ tests/
	@echo "Tutti i controlli passati"

format:
	$(BLACK) src/ tests/
	$(ISORT) src/ tests/
	@echo "Codice formattato!"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.coverage" -delete
	rm -rf .pytest_cache .mypy_cache htmlcov .coverage coverage.xml
	@echo "Pulizia completata!"
