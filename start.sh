#!/bin/sh
set -eu
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
if [ ! -f .venv/installed ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/installed
fi
exec .venv/bin/python app.py
