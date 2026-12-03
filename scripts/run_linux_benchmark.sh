#!/usr/bin/env bash
set -euo pipefail

# EvalForge — Reproducible Linux Execution Wrapper for Milestone 2.2
# Executes all-MiniLM-L6-v2 in an isolated Debian Linux container with pinned dependencies.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

IMAGE_NAME="evalforge-benchmark-linux:latest"

echo "============================================================"
echo " EvalForge — Linux Container Benchmark Execution"
echo "============================================================"

echo "[1/2] Building Linux container image (${IMAGE_NAME})..."
docker build -f Dockerfile.benchmark -t "${IMAGE_NAME}" .

echo "[2/2] Running benchmark inside Linux container..."
docker run --rm \
  -v "${ROOT_DIR}/benchmark/artifacts:/app/benchmark/artifacts" \
  "${IMAGE_NAME}"

echo "============================================================"
echo " [SUCCESS] Benchmark execution finished."
echo " Artifacts persisted to ${ROOT_DIR}/benchmark/artifacts/"
echo "============================================================"
