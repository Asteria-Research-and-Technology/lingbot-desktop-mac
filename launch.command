#!/bin/bash
# Copyright 2026 Don Allen III
# Licensed under the Apache License, Version 2.0. See the LICENSE file.
# Lingbot-Desktop launcher, double-click in Finder or run from a terminal.
# Activates the venv, starts the FastAPI server on :8000, opens the browser.
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "No .venv found. Run the setup steps in README.md first." >&2
  exit 1
fi

# Headless matplotlib backend: the macOS 'macosx' (Cocoa) backend can hard-crash
# (SIGTRAP) when initialized on a thread where Metal/MPS is active. Agg avoids it.
export MPLBACKEND=Agg
# Safety net: let any unsupported MPS op fall back to CPU instead of crashing a run.
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1

# Open the UI once the server answers.
(
  for _ in $(seq 1 60); do
    if curl -s http://localhost:8000/health >/dev/null 2>&1; then
      open http://localhost:8000
      break
    fi
    sleep 0.5
  done
) &

echo "Starting Lingbot-Desktop on http://localhost:8000  (Ctrl-C to stop)"
exec .venv/bin/python server.py
