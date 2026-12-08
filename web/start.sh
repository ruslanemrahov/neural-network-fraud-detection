#!/usr/bin/env bash
# Start the real-time fraud-detection web demo.
#   ./web/start.sh            -> http://localhost:8000 (and on your LAN)
#   PORT=9000 ./web/start.sh  -> use a different port
#
# Runs in the background and survives closing the terminal. Stop it with
# ./web/stop.sh
set -euo pipefail

# ---- locate repo (this script lives in <repo>/web) -------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
cd "$REPO"

PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
PIDFILE="$SCRIPT_DIR/.server.pid"
LOG="$SCRIPT_DIR/server.log"

# ---- already running? ------------------------------------------------------
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "✓ Already running (PID $(cat "$PIDFILE")) -> http://localhost:$PORT"
  exit 0
fi
if pgrep -f "uvicorn web.server" >/dev/null 2>&1; then
  echo "✓ A server is already running -> http://localhost:$PORT"
  echo "  (stop it first with ./web/stop.sh if you want to restart)"
  exit 0
fi

# ---- virtualenv ------------------------------------------------------------
if [ ! -d ".venv" ]; then
  echo "✗ .venv not found. Create it and install deps first:" >&2
  echo "    python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# ---- pre-bake the fast demo cache (once) -----------------------------------
if [ ! -f "$SCRIPT_DIR/demo_data.csv" ]; then
  echo "• Preparing demo data (one-time)…"
  python -m web.prepare_demo || echo "  (prepare skipped; server will rebuild from the dataset)"
fi

# ---- launch ----------------------------------------------------------------
echo "• Starting server on $HOST:$PORT …"
nohup python -m uvicorn web.server:app --host "$HOST" --port "$PORT" > "$LOG" 2>&1 &
echo $! > "$PIDFILE"

# ---- wait until it answers --------------------------------------------------
for _ in $(seq 1 40); do
  if curl -s -m 2 "http://127.0.0.1:$PORT/api/meta" >/dev/null 2>&1; then
    LAN_IP="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^(192\.168|10\.|172\.)' | head -1 || true)"
    echo
    echo "✓ Running (PID $(cat "$PIDFILE"))"
    echo "    Local:   http://localhost:$PORT"
    [ -n "$LAN_IP" ] && echo "    Network: http://$LAN_IP:$PORT   (phone / projector on same Wi-Fi)"
    echo "    Logs:    $LOG"
    echo "    Stop:    ./web/stop.sh"
    exit 0
  fi
  sleep 1
done

echo "✗ Server did not come up in time. Check the log:" >&2
tail -n 20 "$LOG" >&2
exit 1
