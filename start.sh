#!/usr/bin/env bash
# Local / container start. Honors $PORT (Render, HF Spaces) and defaults to 8000 locally.
set -e
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
if [ -x ./venv/bin/uvicorn ]; then UV=./venv/bin/uvicorn
elif [ -x ./.venv-runtime/bin/uvicorn ]; then UV=./.venv-runtime/bin/uvicorn
else UV=uvicorn; fi
exec "$UV" app.server:app --host 0.0.0.0 --port "$PORT"
