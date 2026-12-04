# Launches both FastAPI backend (port 8000) and Vite React frontend (port 5173)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\backend'; uvicorn main:app --host 127.0.0.1 --port 8000 --reload"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"
Write-Host "Started FastAPI (http://127.0.0.1:8000) and Frontend (http://localhost:5173)"
