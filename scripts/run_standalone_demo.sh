#!/usr/bin/env bash
set -euo pipefail

# EvalForge Project 01 - Standalone Demonstration Runner
# Verifies prerequisites, boots P01 independently on an isolated SQLite DB,
# executes BM25+, Dense, and Hybrid RRF evaluations, verifies persistence, and shuts down cleanly.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"

if [ -n "${PYTHON_BIN:-}" ]; then
    PYTHON_CMD="$PYTHON_BIN"
elif [ -x "$REPO_ROOT/.venv311/bin/python" ]; then
    PYTHON_CMD="$REPO_ROOT/.venv311/bin/python"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_CMD="$REPO_ROOT/.venv/bin/python"
else
    PYTHON_CMD="$(command -v python3)"
fi

PORT="${P01_PORT:-8000}"
HOST="${P01_HOST:-127.0.0.1}"
DEMO_MODE="${P01_DEMO_MODE:-live}"
OUTPUT_DIR="${DEMO_OUTPUT_DIR:-$WORKSPACE_ROOT/artifacts/project_verification/P01}"
OUTPUT_LOG="$OUTPUT_DIR/standalone_demo_output.txt"
OUTPUT_JSON="$OUTPUT_DIR/standalone_demo_summary.json"
TMP_DEMO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/p01_demo_XXXXXX")"

mkdir -p "$OUTPUT_DIR" "$TMP_DEMO_DIR/uploads"

echo "================================================================="
echo "Starting P01 Standalone Demonstration (Mode: $DEMO_MODE)"
echo "Repository Root: $REPO_ROOT"
echo "Target Endpoint: http://$HOST:$PORT"
echo "Isolated Temp DB: $TMP_DEMO_DIR/p01_demo.db"
echo "================================================================="

cd "$REPO_ROOT"

# 1. Verify Python and dependency prerequisites
"$PYTHON_CMD" -c "
import sys, fastapi, uvicorn, sqlalchemy, rank_bm25, httpx
print(f'Prerequisites OK: Python {sys.version.split()[0]}, FastAPI {fastapi.__version__}, SQLAlchemy {sqlalchemy.__version__}')
"

if [ "$DEMO_MODE" = "simulated" ]; then
    export DEMO_OUTPUT_JSON="$OUTPUT_JSON"
    "$PYTHON_CMD" "$REPO_ROOT/scripts/standalone_demo.py" --mode simulated 2>&1 | tee "$OUTPUT_LOG"
    exit 0
fi

# 2. Configure isolated database and environment
export APP_ENV="development"
export DATABASE_URL="sqlite:///$TMP_DEMO_DIR/p01_demo.db"
export UPLOAD_DIR="$TMP_DEMO_DIR/uploads"
export SERVICE_TOKEN="${P01_SERVICE_TOKEN:-dev_secret_token_123}"
export VERIFICATION_ENABLED="false"

# Check if port is already occupied
if lsof -ti:"$PORT" >/dev/null 2>&1; then
    echo "Port $PORT is currently occupied. Terminating existing process on $PORT..."
    lsof -ti:"$PORT" | xargs kill -9 2>/dev/null || true
    sleep 1
fi

echo "Launching P01 FastAPI daemon via uvicorn..."
"$PYTHON_CMD" -m uvicorn app.main:app --host "$HOST" --port "$PORT" --log-level warning > "$TMP_DEMO_DIR/uvicorn.log" 2>&1 &
SERVER_PID=$!

cleanup() {
    if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Tearing down P01 server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        echo "P01 server stopped cleanly."
    fi
    rm -rf "$TMP_DEMO_DIR"
}
trap cleanup EXIT

echo "Waiting for P01 /health to respond on http://$HOST:$PORT..."
MAX_WAIT=30
WAIT_COUNT=0
READY=0
while [ $WAIT_COUNT -lt $MAX_WAIT ]; do
    if curl --noproxy "*" -s -f "http://$HOST:$PORT/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 0.5
    WAIT_COUNT=$((WAIT_COUNT + 1))
done

if [ $READY -ne 1 ]; then
    echo "ERROR: P01 server failed to become ready within $MAX_WAIT attempts."
    cat "$TMP_DEMO_DIR/uvicorn.log"
    exit 1
fi

echo "P01 server is healthy. Running standalone demonstration script..."
export P01_URL="http://$HOST:$PORT"
export P01_SERVICE_TOKEN="$SERVICE_TOKEN"
export P01_DEMO_DB_PATH="$TMP_DEMO_DIR/p01_demo.db"
export DEMO_OUTPUT_JSON="$OUTPUT_JSON"

"$PYTHON_CMD" "$REPO_ROOT/scripts/standalone_demo.py" --mode live 2>&1 | tee "$OUTPUT_LOG"

echo "P01 Standalone Demonstration completed successfully."
