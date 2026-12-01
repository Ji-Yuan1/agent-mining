@echo off
setlocal

REM Service port: keep away from Hyper-V reserved ranges (8411-9010)
set PORT=7860
set URL=http://127.0.0.1:%PORT%

REM If already running, just open the page instead of starting a second instance
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 (
    echo [OK] Service already running at %URL%
    start %URL%
    goto :eof
)

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] python not found. Install Python and add it to PATH first.
    pause
    goto :eof
)
python -c "import streamlit" >nul 2>nul
if %errorlevel% neq 0 (
    echo [INFO] streamlit missing, installing requirements...
    pip install -r "%~dp0requirements.txt"
)

cd /d %~dp0
echo Starting app in a minimized window...
start "agent-mining" /min python -m streamlit run app.py --server.port %PORT% --server.address 127.0.0.1 --server.headless true

REM Wait up to 30s for the service, then open the browser
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri '%URL%' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
if %errorlevel%==0 (
    echo [OK] Started at %URL%
    start %URL%
) else (
    echo [ERROR] Start timed out. Check the minimized "agent-mining" window for errors.
    pause
)
