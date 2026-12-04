@echo off
setlocal
set "HERE=%~dp0"
if exist "%HERE%..\..\.venv\Scripts\python.exe" (
  "%HERE%..\..\.venv\Scripts\python.exe" "%HERE%opencode_proxy.py" %*
) else if exist "%HERE%..\.venv\Scripts\python.exe" (
  "%HERE%..\.venv\Scripts\python.exe" "%HERE%opencode_proxy.py" %*
) else (
  python "%HERE%opencode_proxy.py" %*
)
endlocal
