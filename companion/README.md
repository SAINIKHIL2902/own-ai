# Own-AI Local Companion (`own-ai-agent`)

Lightweight local runtime that runs on your laptop (`127.0.0.1:11435`), keeps **Ollama** running on port `11434`, and connects your local LLM directly to the hosted **Own-AI** web workspace.

## Quick Start

### macOS / Linux
```bash
chmod +x run_companion.sh
./run_companion.sh
```

### Windows
Double-click `run_companion.bat` (or run it in Command Prompt).

## Build Standalone Executable (Optional)
```bash
pip install pyinstaller
pyinstaller --onefile --name own-ai-agent agent.py
```
