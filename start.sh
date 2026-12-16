#!/usr/bin/env bash
# One-command start for macOS/Linux: sets up Python dependencies on first run, then opens the app.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  command -v "$PY" >/dev/null || { echo "Python 3.10+ not found. Install it and run ./start.sh again."; exit 1; }
  echo "[setup] Creating a Python virtual environment in .venv ..."
  "$PY" -m venv .venv
fi

.venv/bin/python -c "import sys; sys.exit(sys.version_info < (3, 10))" \
  || { echo "Python 3.10 or newer is required. Delete .venv, install a newer Python and retry."; exit 1; }

# (Re)install dependencies on first run or when requirements.txt has changed.
if ! cmp -s requirements.txt .venv/requirements.installed; then
  echo "[setup] Installing dependencies. The first run takes a few minutes ..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/requirements.installed
fi

exec .venv/bin/python -m odt "$@"
