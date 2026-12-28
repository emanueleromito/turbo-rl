.PHONY: install test lint docs docs-serve

install:
	uv venv --python 3.12 .venv
	uv pip install -e ".[dev]"

test:
	.venv/Scripts/python.exe -m pytest tests -q

lint:
	.venv/Scripts/python.exe -m ruff check src tests scripts examples

docs:
	uvx --with-requirements docs/requirements.txt mkdocs build --strict

docs-serve:
	uvx --with-requirements docs/requirements.txt mkdocs serve
