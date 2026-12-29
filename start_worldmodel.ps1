# WORLDMODEL Milestone 3 — One-Command Local Launcher (Windows PowerShell)
# Starts the FastAPI backend (.venv) and Vite React/3D frontend without duplicates.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $ProjectRoot "frontend"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create it and install requirements first."
    exit 1
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    npm install --no-audit --no-fund
    Pop-Location
}

function Test-PortInUse {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

$backendProc = $null
$frontendProc = $null

try {
    if (Test-PortInUse -Port 8000) {
        Write-Host "[WORLDMODEL] Port 8000 already in use — reusing existing FastAPI backend." -ForegroundColor Yellow
    } else {
        Write-Host "[WORLDMODEL] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
        $backendProc = Start-Process -FilePath $VenvPython `
            -ArgumentList @("-m", "uvicorn", "backend.api.server:app", "--host", "127.0.0.1", "--port", "8000") `
            -WorkingDirectory $ProjectRoot `
            -PassThru -NoNewWindow
        Start-Sleep -Seconds 2
    }

    if (Test-PortInUse -Port 5173) {
        Write-Host "[WORLDMODEL] Port 5173 already in use — reusing existing Vite frontend." -ForegroundColor Yellow
    } else {
        Write-Host "[WORLDMODEL] Starting Vite 3D frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
        $frontendProc = Start-Process -FilePath "npm.cmd" `
            -ArgumentList @("run", "dev") `
            -WorkingDirectory $FrontendDir `
            -PassThru -NoNewWindow
        Start-Sleep -Seconds 2
    }

    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "  WORLDMODEL 3D Scientific Laboratory is running!" -ForegroundColor Green
    Write-Host "  Frontend URL : http://127.0.0.1:5173" -ForegroundColor Cyan
    Write-Host "  Backend API  : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
    Write-Host "  Press Ctrl+C to shut down servers cleanly." -ForegroundColor Gray
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host ""

    while ($true) {
        Start-Sleep -Seconds 1
        if ($backendProc -and $backendProc.HasExited) {
            Write-Host "[WORLDMODEL] Backend process exited with code $($backendProc.ExitCode)." -ForegroundColor Red
            break
        }
        if ($frontendProc -and $frontendProc.HasExited) {
            Write-Host "[WORLDMODEL] Frontend process exited with code $($frontendProc.ExitCode)." -ForegroundColor Red
            break
        }
    }
}
finally {
    Write-Host "`n[WORLDMODEL] Shutting down..." -ForegroundColor Yellow
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[WORLDMODEL] Shutdown complete." -ForegroundColor Green
}
