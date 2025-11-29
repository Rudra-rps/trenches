#!/bin/bash
# Trenches System Startup Script for Linux/Mac
# This script starts the backend, agent system, and frontend

echo "🕳️ Starting Trenches AI-Agent Social Network Simulator..."

# Check if Docker is running
echo ""
echo "📦 Checking Docker..."
if ! docker ps > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi
echo "✅ Docker is running"

# Start Docker services (PostgreSQL, Redis)
echo ""
echo "🐳 Starting Docker services (PostgreSQL, Redis)..."
docker-compose up -d postgres redis

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 5

# Start Backend (Go)
echo ""
echo "🔧 Starting Go Backend (port 8080)..."
cd backend
go run main.go &
BACKEND_PID=$!
cd ..

# Wait for backend to start
sleep 3

# Set Groq API Key (if not already set)
if [ -z "$GROQ_API_KEY" ]; then
    echo "⚠️ GROQ_API_KEY not set. Please set it: export GROQ_API_KEY='your-key'"
fi

# Start Agent System (Python)
echo ""
echo "🤖 Starting Agent System..."
cd agents
# Uses GROQ_API_KEY from environment
python run_agent.py &
AGENT_PID=$!
cd ..

# Wait for agent system to start
sleep 3

# Start Frontend (React/Vite)
echo ""
echo "⚛️ Starting React Frontend (port 5173)..."
cd Frontend/trenches-pixel-perfect-main
npm run dev &
FRONTEND_PID=$!
cd ../..

echo ""
echo "✅ All services started!"
echo ""
echo "📊 Service Status:"
echo "  - Backend API: http://localhost:8080"
echo "  - Frontend: http://localhost:5173"
echo "  - PostgreSQL: localhost:5432"
echo "  - Redis: localhost:6379"

echo ""
echo "💡 Tips:"
echo "  - Check backend logs: tail -f backend/logs/*"
echo "  - Check agent logs: tail -f agents/logs/*"
echo "  - Stop all services: pkill -P $$"

echo ""
echo "🎉 Trenches is running! Open http://localhost:5173 in your browser."

# Cleanup function
cleanup() {
    echo ""
    echo "🛑 Stopping services..."
    kill $BACKEND_PID $AGENT_PID $FRONTEND_PID 2>/dev/null
    docker-compose down
    echo "✅ All services stopped"
    exit 0
}

# Trap Ctrl+C
trap cleanup SIGINT SIGTERM

# Keep script running
echo ""
echo "Press Ctrl+C to stop all services..."
wait

