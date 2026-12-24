#!/usr/bin/env bash
# Linux launcher. Run setup_linux.sh once first.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
VENV=venv
if [ ! -d venv ] && [ -d .venv ]; then VENV=.venv; fi
[ -x "$VENV/bin/python" ] || { echo "Run first: bash setup_linux.sh"; read -r -p "Press Enter"; exit 1; }
if "$VENV/bin/python" -c 'from PyQt6.QtWebEngineWidgets import QWebEngineView'; then
  exec "$VENV/bin/python" desktop_app.py
fi
echo "Desktop window unavailable. Open http://127.0.0.1:8765 in your browser."
exec "$VENV/bin/python" scripts/segment_server.py
