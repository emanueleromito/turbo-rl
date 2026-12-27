.PHONY: install test lint report

install:
	uv venv --python 3.12 .venv
	uv pip install -e ".[dev]"

test:
	.venv/Scripts/python.exe -m pytest tests -q

lint:
	.venv/Scripts/python.exe -m ruff check src tests scripts

report:
	python experiments/first-gpu-runs/code/make_report_assets.py
	cd experiments/first-gpu-runs/report && latexmk -pdf main.tex
