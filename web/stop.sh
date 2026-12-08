#!/usr/bin/env bash
# Stop the real-time fraud-detection web demo.
#   ./web/stop.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$SCRIPT_DIR/.server.pid"
stopped=0

# ---- stop by recorded PID first -------------------------------------------
if [ -f "$PIDFILE" ]; then
  PID="$(cat "$PIDFILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null && stopped=1
    # give it a moment, then force if still alive
    sleep 1
    kill -0 "$PID" 2>/dev/null && kill -9 "$PID" 2>/dev/null
  fi
  rm -f "$PIDFILE"
fi

# ---- sweep any stragglers --------------------------------------------------
if pgrep -f "uvicorn web.server" >/dev/null 2>&1; then
  pkill -f "uvicorn web.server" 2>/dev/null && stopped=1
  sleep 1
  pkill -9 -f "uvicorn web.server" 2>/dev/null || true
fi

if [ "$stopped" -eq 1 ]; then
  echo "✓ Server stopped."
else
  echo "• No running server found."
fi
