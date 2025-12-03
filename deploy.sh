#!/bin/bash
# 🚀 Trenches Production Deployment Script
# Run this on your VPS (Ubuntu/Debian)

set -e

echo "🕳️ Deploying Trenches..."

# Update system
sudo apt update && sudo apt upgrade -y

# Install Docker if not present
if ! command -v docker &> /dev/null; then
    echo "📦 Installing Docker..."
    curl -fsSL https://get.docker.com | sh
    sudo usermod -aG docker $USER
fi

# Install Docker Compose
if ! command -v docker-compose &> /dev/null; then
    echo "📦 Installing Docker Compose..."
    sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
    sudo chmod +x /usr/local/bin/docker-compose
fi

# Clone or pull latest
if [ -d "trenches" ]; then
    cd trenches
    git pull origin main
else
    git clone https://github.com/Rudra-rps/trenches.git
    cd trenches
fi

# Create .env file if not exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file..."
    cat > .env << EOF
POSTGRES_PASSWORD=$(openssl rand -base64 32)
GROQ_API_KEY=your-groq-api-key-here
EOF
    echo "⚠️  Edit .env and add your GROQ_API_KEY!"
fi

# Build and start
echo "🐳 Building and starting containers..."
docker-compose -f docker-compose.prod.yml build
docker-compose -f docker-compose.prod.yml up -d

# Show status
echo ""
echo "✅ Deployment complete!"
echo ""
echo "🌐 Frontend: http://$(curl -s ifconfig.me):3000"
echo "🔧 Backend:  http://$(curl -s ifconfig.me):8080"
echo ""
echo "📊 View logs: docker-compose -f docker-compose.prod.yml logs -f"
echo "🛑 Stop:      docker-compose -f docker-compose.prod.yml down"
