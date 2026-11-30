#!/usr/bin/env bash
# Start the Neural Band demo on http://localhost:8000 (run from anywhere).
set -e
cd "$(dirname "$0")/.."
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r demo/requirements.txt
fi
exec .venv/bin/python -m demo.app "$@"
