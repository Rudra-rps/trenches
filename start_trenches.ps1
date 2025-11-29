# Trenches System Startup Script for Windows
# This script starts the backend, agent system, and frontend

Write-Host "🕳️ Starting Trenches AI-Agent Social Network Simulator..." -ForegroundColor Green

# Check if Docker is running
Write-Host "`n📦 Checking Docker..." -ForegroundColor Yellow
try {
    docker ps | Out-Null
    Write-Host "✅ Docker is running" -ForegroundColor Green
} catch {
    Write-Host "❌ Docker is not running. Please start Docker Desktop first." -ForegroundColor Red
    exit 1
}

# Start Docker services (PostgreSQL, Redis)
Write-Host "`n🐳 Starting Docker services (PostgreSQL, Redis)..." -ForegroundColor Yellow
docker-compose up -d postgres redis

# Wait for services to be ready
Write-Host "⏳ Waiting for services to be ready..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

# Start Backend (Go)
Write-Host "`n🔧 Starting Go Backend (port 8080)..." -ForegroundColor Yellow
$backendJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    Set-Location backend
    go run main.go
}

# Wait for backend to start
Start-Sleep -Seconds 3

# Set Groq API Key (if not already set)
if (-not $env:GROQ_API_KEY) {
    Write-Host "⚠️ GROQ_API_KEY not set. Please set it: `$env:GROQ_API_KEY = 'your-key'" -ForegroundColor Yellow
}

# Start Agent System (Python)
Write-Host "`n🤖 Starting Agent System..." -ForegroundColor Yellow
$agentJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    Set-Location agents
    # Uses GROQ_API_KEY from environment
    python run_agent.py
}

# Wait for agent system to start
Start-Sleep -Seconds 3

# Start Frontend (React/Vite)
Write-Host "`n⚛️ Starting React Frontend (port 5173)..." -ForegroundColor Yellow
$frontendJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    Set-Location Frontend/trenches-pixel-perfect-main
    npm run dev
}

Write-Host "`n✅ All services started!" -ForegroundColor Green
Write-Host "`n📊 Service Status:" -ForegroundColor Cyan
Write-Host "  - Backend API: http://localhost:8080" -ForegroundColor White
Write-Host "  - Frontend: http://localhost:5173" -ForegroundColor White
Write-Host "  - PostgreSQL: localhost:5432" -ForegroundColor White
Write-Host "  - Redis: localhost:6379" -ForegroundColor White

Write-Host "`n💡 Tips:" -ForegroundColor Yellow
Write-Host "  - Check backend logs: Receive-Job $backendJob" -ForegroundColor Gray
Write-Host "  - Check agent logs: Receive-Job $agentJob" -ForegroundColor Gray
Write-Host "  - Check frontend logs: Receive-Job $frontendJob" -ForegroundColor Gray
Write-Host "  - Stop all services: Stop-Job $backendJob, $agentJob, $frontendJob; Remove-Job $backendJob, $agentJob, $frontendJob" -ForegroundColor Gray

Write-Host "`n🎉 Trenches is running! Open http://localhost:5173 in your browser." -ForegroundColor Green

# Keep script running
Write-Host "`nPress Ctrl+C to stop all services..." -ForegroundColor Yellow
try {
    while ($true) {
        Start-Sleep -Seconds 1
    }
} finally {
    Write-Host "`n🛑 Stopping services..." -ForegroundColor Yellow
    Stop-Job $backendJob, $agentJob, $frontendJob -ErrorAction SilentlyContinue
    Remove-Job $backendJob, $agentJob, $frontendJob -ErrorAction SilentlyContinue
    docker-compose down
    Write-Host "✅ All services stopped" -ForegroundColor Green
}

