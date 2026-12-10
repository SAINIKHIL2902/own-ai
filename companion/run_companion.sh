#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ ! -d ".venv" ]; then
  echo "Setting up Own-AI Local Companion environment..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip -q
  .venv/bin/pip install -r requirements.txt -q
fi

echo "Starting Own-AI Local Companion on http://127.0.0.1:11435 ..."
exec .venv/bin/python agent.py
