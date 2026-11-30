@echo off
REM Start the Neural Band demo on http://localhost:8000
cd /d "%~dp0.."
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip install -r demo\requirements.txt
)
.venv\Scripts\python -m demo.app %*
