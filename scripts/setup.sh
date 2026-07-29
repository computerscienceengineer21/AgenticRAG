#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

CI_MODE=0
START_API=1
FOREGROUND_API=0
SKIP_DOCKER=0
SKIP_HEALTHCHECKS=0
INSTALL_SCOPE="dev"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
API_LOG_FILE="${API_LOG_FILE:-$PROJECT_ROOT/.setup-api.log}"
API_PID_FILE="${API_PID_FILE:-$PROJECT_ROOT/.setup-api.pid}"

usage() {
    cat <<'EOF'
Usage: bash scripts/setup.sh [options]

Bootstraps AgenticRAG from scratch for local development or CI/CD:
  1. Ensures uv is installed
  2. Creates .venv if needed
  3. Installs dependencies
  4. Creates a default .env if missing
  5. Starts qdrant, elasticsearch, and phoenix
  6. Starts the FastAPI server and verifies health

Options:
  --ci                 Use CI-oriented install defaults
  --prod               Install production dependencies only
  --no-api             Do not start the FastAPI server
  --foreground-api     Run the FastAPI server in the foreground
  --skip-docker        Skip docker compose startup
  --skip-healthchecks  Do not wait on service or API health
  --help               Show this help message

Examples:
  bash scripts/setup.sh
  bash scripts/setup.sh --ci
  bash scripts/setup.sh --prod --no-api
EOF
}

log() {
    printf '[setup] %s\n' "$*"
}

fail() {
    printf '[setup] ERROR: %s\n' "$*" >&2
    exit 1
}

require_command() {
    local cmd="$1"
    command -v "$cmd" >/dev/null 2>&1 || fail "Required command not found: $cmd"
}

install_uv() {
    if command -v uv >/dev/null 2>&1; then
        return
    fi

    require_command curl
    log "uv not found; installing via official installer"
    curl -LsSf https://astral.sh/uv/install.sh | sh

    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    fi

    command -v uv >/dev/null 2>&1 || fail "uv installation completed but uv is still not on PATH"
}

create_default_env() {
    if [ -f "$PROJECT_ROOT/.env" ]; then
        return
    fi

    log "Creating default .env"
    cat > "$PROJECT_ROOT/.env" <<'EOF'
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:31b-cloud
OLLAMA_EMBEDDING_BASE_URL=https://your-ollama-host.example.com
OLLAMA_EMBEDDING_MODEL=bge-m3
OLLAMA_EMBEDDING_PROVIDER=ollama

QDRANT_URL=http://localhost:6333
ELASTICSEARCH_URL=http://localhost:9200
ELASTICSEARCH_INDEX_NAME=chunks

PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=http://localhost:4318
EOF
}

wait_for_http() {
    local name="$1"
    local url="$2"
    local attempts="${3:-60}"
    local sleep_seconds="${4:-2}"
    local i

    for ((i=1; i<=attempts; i++)); do
        if curl -fsS "$url" >/dev/null 2>&1; then
            log "$name is ready at $url"
            return 0
        fi
        sleep "$sleep_seconds"
    done

    fail "$name did not become ready at $url"
}

install_dependencies() {
    log "Creating virtual environment"
    uv venv

    if [ "$INSTALL_SCOPE" = "prod" ]; then
        log "Installing production dependencies"
        uv pip install -e .
        return
    fi

    log "Installing development dependencies"
    uv pip install -e ".[dev,test,docs,lint]"
}

start_docker_services() {
    [ "$SKIP_DOCKER" -eq 1 ] && return

    require_command docker
    log "Starting qdrant, elasticsearch, and phoenix"
    docker compose up -d qdrant elasticsearch phoenix

    if [ "$SKIP_HEALTHCHECKS" -eq 1 ]; then
        return
    fi

    wait_for_http "Qdrant" "http://localhost:6333/collections"
    wait_for_http "Elasticsearch" "http://localhost:9200/_cluster/health"
    wait_for_http "Phoenix" "http://localhost:6006"
}

stop_existing_api() {
    if [ -f "$API_PID_FILE" ]; then
        local old_pid
        old_pid="$(cat "$API_PID_FILE" 2>/dev/null || true)"
        if [ -n "$old_pid" ] && kill -0 "$old_pid" >/dev/null 2>&1; then
            log "Stopping previously started API process $old_pid"
            kill "$old_pid" >/dev/null 2>&1 || true
        fi
        rm -f "$API_PID_FILE"
    fi
}

start_api() {
    [ "$START_API" -eq 0 ] && return

    if [ "$FOREGROUND_API" -eq 1 ]; then
        log "Starting API in foreground on http://localhost:$API_PORT"
        exec uv run uvicorn apps.api.main:app --host "$API_HOST" --port "$API_PORT"
    fi

    stop_existing_api

    log "Starting API in background on http://localhost:$API_PORT"
    uv run uvicorn apps.api.main:app --host "$API_HOST" --port "$API_PORT" >"$API_LOG_FILE" 2>&1 &
    local api_pid=$!
    echo "$api_pid" > "$API_PID_FILE"
    log "API logs: $API_LOG_FILE"
    log "API pid file: $API_PID_FILE"

    if [ "$SKIP_HEALTHCHECKS" -eq 0 ]; then
        wait_for_http "API" "http://localhost:$API_PORT/api/v1/health"
    fi
}

print_summary() {
    log "Setup complete"
    printf '\n'
    printf 'API:          http://localhost:%s\n' "$API_PORT"
    printf 'Swagger UI:   http://localhost:%s/docs\n' "$API_PORT"
    printf 'Health:       http://localhost:%s/api/v1/health\n' "$API_PORT"
    printf 'Qdrant:       http://localhost:6333\n'
    printf 'Elasticsearch:http://localhost:9200\n'
    printf 'Phoenix UI:   http://localhost:6006\n'
    printf '\n'

    if [ "$START_API" -eq 1 ] && [ "$FOREGROUND_API" -eq 0 ]; then
        printf 'To stop the API started by this script:\n'
        printf '  kill "$(cat %s)"\n' "$API_PID_FILE"
        printf '\n'
    fi

    if [ "$SKIP_DOCKER" -eq 0 ]; then
        printf 'To stop local infrastructure:\n'
        printf '  docker compose stop qdrant elasticsearch phoenix\n'
        printf '\n'
    fi
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --ci)
                CI_MODE=1
                FOREGROUND_API=0
                ;;
            --prod)
                INSTALL_SCOPE="prod"
                ;;
            --no-api)
                START_API=0
                ;;
            --foreground-api)
                FOREGROUND_API=1
                ;;
            --skip-docker)
                SKIP_DOCKER=1
                ;;
            --skip-healthchecks)
                SKIP_HEALTHCHECKS=1
                ;;
            --help|-h)
                usage
                exit 0
                ;;
            *)
                fail "Unknown option: $1"
                ;;
        esac
        shift
    done
}

main() {
    parse_args "$@"

    if [ "$CI_MODE" -eq 1 ]; then
        INSTALL_SCOPE="${INSTALL_SCOPE:-dev}"
    fi

    install_uv
    create_default_env
    install_dependencies
    start_docker_services
    start_api
    print_summary
}

main "$@"
