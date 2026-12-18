@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
if not exist .venv\installed (
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
    echo ready>.venv\installed
)
.venv\Scripts\python.exe app.py
exit /b
:fail
echo Install Python 3.12 and check your internet connection.
pause
