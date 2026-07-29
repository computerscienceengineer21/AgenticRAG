.PHONY: help setup install dev-install test test-unit test-integration test-e2e test-coverage lint format typecheck check run-api run-api-prod dev-up run-worker run-scheduler run-phoenix run-phoenix-logs stop-phoenix eval eval-generate failures migrate clean docs

help:
	@echo "Available commands:"
	@echo "  setup            Bootstrap the full local project from scratch"
	@echo "  install          Install production dependencies"
	@echo "  dev-install      Install all dependencies including dev"
	@echo "  test             Run all tests"
	@echo "  test-unit        Run unit tests"
	@echo "  test-integration Run integration tests"
	@echo "  test-e2e         Run end-to-end tests"
	@echo "  test-coverage    Run tests with coverage report"
	@echo "  lint             Run linters"
	@echo "  format           Format code"
	@echo "  typecheck        Run type checker"
	@echo "  check            Run all checks (lint, format, typecheck)"
	@echo "  run-api          Run API server (development)"
	@echo "  run-api-prod     Run API server (production)"
	@echo "  dev-up           Start qdrant, elasticsearch, phoenix, then run the API"
	@echo "  run-worker       Run Celery worker"
	@echo "  run-scheduler    Run Celery scheduler"
	@echo "  run-phoenix      Start Arize Phoenix (UI:6006, OTLP gRPC:4317, OTLP HTTP:4318)"
	@echo "  run-phoenix-logs Tail Arize Phoenix logs"
	@echo "  stop-phoenix     Stop Arize Phoenix"
	@echo "  eval             Run evaluation pipeline against a dataset"
	@echo "  eval-generate    Generate synthetic evaluation dataset from corpus"
	@echo "  failures         Analyse failures from evaluation report"
	@echo "  migrate          Run database migrations"
	@echo "  clean            Clean temporary files"
	@echo "  docs             Build documentation"

setup:
	bash scripts/setup.sh

install:
	uv pip install -e .

dev-install:
	uv pip install -e ".[dev,test,docs,lint]"

test:
	pytest
test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

test-e2e:
	pytest tests/e2e -v

test-coverage:
	pytest --cov --cov-report=html --cov-report=term

lint:
	ruff check packages/ apps/ tests/

format:
	black packages/ apps/ tests/
	ruff check --fix packages/ apps/ tests/

typecheck:
	mypy packages/ apps/

check: lint typecheck
	@echo "All checks passed!"

run-api:
	uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000

run-api-prod:
	uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --workers 4

dev-up:
	docker compose up -d qdrant elasticsearch phoenix
	@echo "Qdrant: http://localhost:6333"
	@echo "Elasticsearch: http://localhost:9200"
	@echo "Phoenix UI: http://localhost:6006"
	uv run uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000

run-worker:
	celery -A apps.worker.celery_app worker --loglevel=info

run-scheduler:
	celery -A apps.worker.celery_app beat --loglevel=info

run-phoenix:
	docker compose up -d phoenix
	@echo "Phoenix UI: http://localhost:6006"
	@echo "OTLP gRPC: http://localhost:4317"
	@echo "OTLP HTTP: http://localhost:4318"

run-phoenix-logs:
	docker compose logs -f phoenix

stop-phoenix:
	docker compose stop phoenix

# ---------------------------------------------------------------------------
# Evaluation targets
# ---------------------------------------------------------------------------

## Run evaluation pipeline
## Usage: make eval DATASET=./data/evaluation_datasets/my_dataset.jsonl
##        make eval DATASET=./data/... OUTPUT=report.json CONFIG=configs/observability.yaml
eval:
	@if [ -z "$(DATASET)" ]; then \
		echo "Error: DATASET is required. Usage: make eval DATASET=path/to/dataset.jsonl"; \
		exit 1; \
	fi
	python -m scripts.run_evaluation \
		--dataset "$(DATASET)" \
		--output "$(or $(OUTPUT),evaluation_report.json)" \
		$(if $(CONFIG),--config "$(CONFIG)",)

## Generate a synthetic evaluation dataset from a corpus JSONL file
## Usage: make eval-generate CORPUS=./data/corpus.jsonl N=100
eval-generate:
	@if [ -z "$(CORPUS)" ]; then \
		echo "Error: CORPUS is required. Usage: make eval-generate CORPUS=path/to/corpus.jsonl N=100"; \
		exit 1; \
	fi
	python -m scripts.generate_synthetic_dataset \
		--corpus "$(CORPUS)" \
		--num-questions "$(or $(N),50)" \
		--output "$(or $(OUTPUT),./data/evaluation_datasets/synthetic_dataset.jsonl)" \
		--types "$(or $(TYPES),factoid,multi_hop)"

## Analyse failures from an evaluation report
## Usage: make failures REPORT=evaluation_report.json
failures:
	@if [ -z "$(REPORT)" ]; then \
		echo "Error: REPORT is required. Usage: make failures REPORT=evaluation_report.json"; \
		exit 1; \
	fi
	python -m scripts.analyse_failures \
		--report "$(REPORT)" \
		--output "$(or $(OUTPUT),failure_summary.json)"

migrate:
	alembic upgrade head

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.coverage" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	rm -rf dist
	rm -rf build
	rm -rf *.egg-info

docs:
	mkdocs build
