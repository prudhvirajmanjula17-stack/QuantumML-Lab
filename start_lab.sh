#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3.12 -m venv .venv
  .venv/bin/python -m pip install -r requirements-app.lock
fi
if ! .venv/bin/python -c 'import fastapi, uvicorn, qiskit, pylatexenc' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements-app.lock
fi
if [[ ! -x frontend/node_modules/.bin/next ]]; then
  npm ci --prefix frontend
fi
.venv/bin/python - <<'PY'
import socket
for port in (3000,8000):
    with socket.socket() as s:
        try: s.bind(("127.0.0.1",port))
        except OSError: raise SystemExit(f"Port {port} is in use. Stop the other service and retry.")
PY
mkdir -p local_runs/.mpl
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/local_runs/.mpl"
export NEXT_TELEMETRY_DISABLED=1
api_pid=""
ui_pid=""
cleanup() {
  trap - EXIT INT TERM
  [[ -z "$ui_pid" ]] || kill "$ui_pid" 2>/dev/null || true
  [[ -z "$api_pid" ]] || kill "$api_pid" 2>/dev/null || true
  [[ -z "$ui_pid" ]] || wait "$ui_pid" 2>/dev/null || true
  [[ -z "$api_pid" ]] || wait "$api_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 &
api_pid=$!
.venv/bin/python - <<'PY'
import time,urllib.request
for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=1).close()
        break
    except OSError: time.sleep(.5)
else: raise SystemExit("API did not become ready")
PY
(cd frontend && exec node node_modules/next/dist/bin/next dev --hostname 127.0.0.1 --port 3000) &
ui_pid=$!
echo "QuantumML Lab: http://127.0.0.1:3000"
echo "API documentation: http://127.0.0.1:8000/docs"
while kill -0 "$api_pid" 2>/dev/null && kill -0 "$ui_pid" 2>/dev/null; do sleep 1; done
echo "A service stopped. Shutting down." >&2
exit 1
