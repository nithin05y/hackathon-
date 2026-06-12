#!/usr/bin/env bash
# ============================================================
# stop_server.sh
# Stops the mock vLLM server started by start_server.sh.
#
# Usage:
#   bash stop_server.sh
# ============================================================
if pkill -f "mock_vllm.server" 2>/dev/null; then
    echo "Server stopped."
else
    echo "No running server found (it may already be stopped)."
fi
