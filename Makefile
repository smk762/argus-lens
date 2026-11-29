.DEFAULT_GOAL := help
DIST := dist
UV := uv

.PHONY: help install dev lint fmt test build clean smoke check docs-cli supabase-start supabase-stop test-supabase

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv + editable install (core deps only)
	$(UV) venv
	$(UV) pip install -e .

dev:  ## Create .venv + editable install with the extras CI tests with (dev, server, cli, lineage)
	$(UV) venv
	$(UV) pip install -e ".[dev,server,cli,lineage]"

lint:  ## Run ruff linter
	$(UV) run --no-sync ruff check src/ tests/ workflows/

fmt:  ## Auto-format with ruff
	$(UV) run --no-sync ruff format src/ tests/ workflows/
	$(UV) run --no-sync ruff check --fix src/ tests/ workflows/

test:  ## Run pytest
	$(UV) run --no-sync pytest --tb=short -q

build: clean  ## Build sdist + wheel into dist/
	$(UV) build
	@echo ""
	@ls -lh $(DIST)/
	@echo ""
	@echo "Wheel: $$(ls $(DIST)/*.whl)"

clean:  ## Remove build artifacts
	rm -rf $(DIST) build src/*.egg-info src/argus_lens/*.egg-info

smoke: build  ## Build wheel, install in throwaway venv, smoke-test import
	$(eval TMPVENV := $(shell mktemp -d))
	$(UV) venv $(TMPVENV)/venv
	$(UV) pip install --python $(TMPVENV)/venv $(DIST)/*.whl
	$(TMPVENV)/venv/bin/python -c \
		"from argus_lens import ArgusLens, __version__; print(f'argus-lens {__version__} OK')"
	rm -rf $(TMPVENV)

docs-cli:  ## Regenerate docs/cli.md with the locked Typer (its output format varies by version)
	$(UV) run --frozen --extra cli typer argus_lens.cli utils docs --name argus-lens --output docs/cli.md

check: lint test build  ## Full local CI: lint + test + build
	@echo ""
	@echo "All checks passed."

# The local Supabase stack for the dataset exporter's tests (#161). Local only; needs Docker and Node.
SUPABASE := npx -y supabase@3.4.0
SUPABASE_SKIP := imgproxy,postgres-meta,supavisor,vector,logflare
# argus-lightbox's committed synthetic fixture, when the sibling repo is checked out (else that test skips).
LIGHTBOX_DATA ?= ../argus-lightbox/web/public/data

supabase-start:  ## Start the local Supabase stack (applies supabase/migrations)
	$(SUPABASE) start -x $(SUPABASE_SKIP)

supabase-stop:  ## Stop the local Supabase stack (keeps its data volumes)
	$(SUPABASE) stop

test-supabase:  ## Run the dataset exporter tests against the running local stack
	@eval "$$($(SUPABASE) status -o env 2>/dev/null | grep -E '^(API_URL|SECRET_KEY|ANON_KEY|DB_URL)=')" && \
		LENS_TEST_SUPABASE_URL="$$API_URL" LENS_TEST_SUPABASE_KEY="$$SECRET_KEY" LENS_TEST_PG_URL="$$DB_URL" \
		LENS_TEST_SUPABASE_ANON_KEY="$$ANON_KEY" \
		LENS_TEST_LIGHTBOX_DATA="$(wildcard $(LIGHTBOX_DATA))" \
		$(UV) run --no-sync pytest tests/test_dataset_export.py tests/test_supabase_export.py \
			tests/test_supabase_storage.py -q -rs
