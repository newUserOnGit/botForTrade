.PHONY: install fmt lint typecheck test data init-db precommit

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

precommit:
	uv run pre-commit run --all-files
