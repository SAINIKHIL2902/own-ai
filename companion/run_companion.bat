@echo off
cd /d "%~dp0"
if not exist ".venv" (
  echo Setting up Own-AI Local Companion environment...
  python -m venv .venv
  .venv\Scripts\pip install --upgrade pip -q
  .venv\Scripts\pip install -r requirements.txt -q
)
echo Starting Own-AI Local Companion on http://127.0.0.1:11435 ...
.venv\Scripts\python agent.py
