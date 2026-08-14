.PHONY: install fmt lint typecheck test data init-db backtest validate dry-run report healthcheck precommit

install:
	uv sync

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .

typecheck:
	uv run mypy

test:
	uv run pytest

data:
	uv run tradingbot data pull

init-db:
	uv run tradingbot data init-db

backtest:
	uv run tradingbot backtest run

validate:
	uv run tradingbot validate run

dry-run:
	uv run tradingbot live run

report:
	uv run tradingbot report daily

healthcheck:
	uv run tradingbot ops healthcheck

precommit:
	uv run pre-commit run --all-files
