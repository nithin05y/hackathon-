#!/usr/bin/env bash
# ============================================================
# start_server.sh
# Starts the mock vLLM server in the background so you can run
# ask.py as many times as you like without restarting it.
#
# Usage:
#   bash start_server.sh
#
# To stop it later:
#   bash stop_server.sh
# ============================================================
cd "$(dirname "$0")"

export FAKE_EMBEDDINGS=1
export VLLM_URL=http://localhost:8000/v1
export MODEL_PATH=mock-semikong

if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    echo "Server is already running on port 8000 — nothing to do."
    exit 0
fi

nohup python -m mock_vllm.server > server.log 2>&1 &
disown

echo "Starting server (this takes a couple of seconds)..."
for i in $(seq 1 20); do
    if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
        echo "Server is ready! You can now run:  python ask.py \"your question\""
        exit 0
    fi
    sleep 0.3
done

echo "Server did not start in time — check server.log for details."
exit 1
