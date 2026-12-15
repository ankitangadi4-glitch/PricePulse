@echo off
setlocal
set "APP_DIR=%~dp0"
set "PYTHON=%APP_DIR%.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8000"

if not exist "%PYTHON%" (
    echo PricePulse Python environment was not found.
    echo Run: python -m venv .venv
    echo Then: .venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    pause
    exit /b 1
)

powershell.exe -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/docs' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if errorlevel 1 (
    powershell.exe -NoProfile -Command "Start-Process -FilePath '%PYTHON%' -ArgumentList '-m uvicorn app.main:app --host 127.0.0.1 --port 8000' -WorkingDirectory '%APP_DIR%backend' -WindowStyle Normal"

    for /L %%i in (1,1,45) do (
        powershell.exe -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/docs' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
        if not errorlevel 1 goto ready
        timeout /t 1 /nobreak >nul
    )

    echo PricePulse did not start. Check the PricePulse API window for errors.
    pause
    exit /b 1
)

:ready
powershell.exe -NoProfile -Command "Start-Process '%URL%'"
endlocal
