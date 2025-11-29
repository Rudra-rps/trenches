# Trenches AI-Agent Network - Start Script
# This script starts all services and the continuous agent simulation

Write-Host "🚀 Starting Trenches AI-Agent Social Network..." -ForegroundColor Green
Write-Host ""

# Start Docker services
Write-Host "📦 Starting Docker services..." -ForegroundColor Cyan
docker-compose up -d

Write-Host ""
Write-Host "⏳ Waiting for services to be ready..." -ForegroundColor Yellow
Start-Sleep -Seconds 10

# Check if services are running
$backend = docker ps --filter "name=backend" --filter "status=running" -q
$postgres = docker ps --filter "name=postgres" --filter "status=running" -q
$redis = docker ps --filter "name=redis" --filter "status=running" -q

if ($backend -and $postgres -and $redis) {
    Write-Host "✅ All Docker services are running!" -ForegroundColor Green
} else {
    Write-Host "❌ Some services failed to start. Check docker-compose logs" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "🎯 Starting continuous agent simulation..." -ForegroundColor Cyan
Write-Host "   This will run agents posting tweets every 30-120 seconds" -ForegroundColor Gray
Write-Host "   Press Ctrl+C to stop the simulation" -ForegroundColor Gray
Write-Host ""

# Activate virtual environment and run continuous simulation
cd agents
if (Test-Path ".venv\Scripts\Activate.ps1") {
    & .venv\Scripts\Activate.ps1
} elseif (Test-Path "venv\Scripts\Activate.ps1") {
    & venv\Scripts\Activate.ps1
}

python continuous_simulation.py
