.DEFAULT_GOAL := help

override PY_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
override PY_VENV := $(PY_ROOT)/.venv
PYTHON := $(PY_VENV)/bin/python
UV := UV_PROJECT_ENVIRONMENT="$(PY_VENV)" uv
PACKAGE ?=
GROUP ?=
OUTPUT ?= $(PY_ROOT)/runs/vector-validation

.PHONY: help init check-uv deps-sync deps-add deps-remove deps-update venv-recreate reinit test validate-examples check ci

help:
	@printf '%s\n' \
		'make init                  Set up .venv from uv.lock' \
		'make deps-sync             Sync .venv without changing uv.lock' \
		'make deps-add PACKAGE=...  Add a dependency (optional GROUP=...)' \
		'make deps-remove PACKAGE=...  Remove a dependency (optional GROUP=...)' \
		'make deps-update [PACKAGE=...]  Upgrade allowed versions and run checks' \
		'make venv-recreate         Replace only .venv and sync from uv.lock' \
		'make reinit                Recreate .venv, then run init' \
		'make test                  Run unit and CLI tests' \
		'make validate-examples [OUTPUT=runs/vector-validation]  Verify saved and fresh SVG-to-STL exports' \
		'make check / make ci       Run the local test gate'

init: deps-sync

check-uv:
	@command -v uv >/dev/null || { printf '%s\n' 'uv is required: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }

deps-sync: check-uv
	@$(UV) sync --project "$(PY_ROOT)" --locked

deps-add: check-uv
	@test -n "$(strip $(PACKAGE))" || { printf '%s\n' 'Usage: make deps-add PACKAGE=... [GROUP=...]' >&2; exit 1; }
	@$(UV) add --project "$(PY_ROOT)" $(if $(strip $(GROUP)),--group "$(GROUP)") -- "$(PACKAGE)"

deps-remove: check-uv
	@test -n "$(strip $(PACKAGE))" || { printf '%s\n' 'Usage: make deps-remove PACKAGE=... [GROUP=...]' >&2; exit 1; }
	@$(UV) remove --project "$(PY_ROOT)" $(if $(strip $(GROUP)),--group "$(GROUP)") -- "$(PACKAGE)"

deps-update: check-uv
	@$(UV) lock --project "$(PY_ROOT)" $(if $(strip $(PACKAGE)),--upgrade-package "$(PACKAGE)",--upgrade)
	@$(MAKE) -C "$(PY_ROOT)" check
	@git -C "$(PY_ROOT)" diff --stat HEAD -- uv.lock

venv-recreate: check-uv
	@test ! -L "$(PY_VENV)" && { test ! -e "$(PY_VENV)" || test -f "$(PY_VENV)/pyvenv.cfg"; } || { \
		printf 'Refusing to replace %s: expected a local virtual environment or an absent path\n' "$(PY_VENV)" >&2; exit 1; }
	@$(UV) venv --project "$(PY_ROOT)" --clear "$(PY_VENV)"
	@$(MAKE) -C "$(PY_ROOT)" deps-sync

reinit:
	@$(MAKE) -C "$(PY_ROOT)" venv-recreate
	@$(MAKE) -C "$(PY_ROOT)" init

test: deps-sync
	@cd "$(PY_ROOT)" && "$(PYTHON)" -m unittest discover -s tests -q

validate-examples: deps-sync
	@"$(PYTHON)" "$(PY_ROOT)/scripts/validate_examples.py" --output "$(OUTPUT)"

check: test

ci: check
