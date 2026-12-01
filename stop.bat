@echo off
setlocal

set PORT=7860

REM Find the process listening on the port and kill it.
REM Matching by port is more reliable than matching by window/process name.
powershell -NoProfile -Command "$conns = Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue; if (-not $conns) { Write-Host '[OK] Service is not running'; exit 0 }; $procIds = $conns | Select-Object -ExpandProperty OwningProcess -Unique; foreach ($procId in $procIds) { try { Stop-Process -Id $procId -Force -ErrorAction Stop; Write-Host ('[OK] Stopped process ' + $procId) } catch { Write-Host ('[ERROR] Failed to stop process ' + $procId + ': ' + $_.Exception.Message) } }"

pause
