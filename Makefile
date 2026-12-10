UV ?= uv

.PHONY: install lint type test check

install:
	$(UV) sync
	$(UV) run pre-commit install

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

type:
	$(UV) run mypy

test:
	$(UV) run pytest

check: lint type test
