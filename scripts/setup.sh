#!/bin/bash
# Setup script for Agentic RAG platform

set -e

echo "Setting up Agentic RAG platform..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "Error: uv is not installed. Please install uv first."
    echo "Visit: https://github.com/astral-sh/uv"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
uv venv

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
uv pip install -e ".[dev,test,docs]"

# Copy environment file
if [ ! -f .env ]; then
    echo "Creating .env file..."
    cp .env.example .env
    echo "Please update .env with your configuration"
fi

# Start infrastructure services
echo "Starting infrastructure services..."
docker-compose up -d

# Wait for services to be ready
echo "Waiting for services to be ready..."
sleep 10

# Run database migrations
echo "Running database migrations..."
# alembic upgrade head

echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Update .env with your API keys and configuration"
echo "2. Run 'make run-api' to start the API server"
echo "3. Visit http://localhost:8000/docs for API documentation"
