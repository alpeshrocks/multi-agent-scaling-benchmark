.PHONY: setup lint typecheck test check results report demo

MODEL ?= llama3.2:latest

setup:  ## install the locked dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## run any unfinished chunks through the heavy queue (needs Ollama), then rebuild the report
	uv run python scripts/run_study.py --model $(MODEL)
	uv run agentscale report

report:  ## rebuild results/summary.json, results/RESULTS.md and the README table from raw rows
	uv run agentscale report

demo:  ## offline replay of recorded episodes; calls no model
	uv run agentscale demo
