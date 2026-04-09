#!/bin/bash
# Startup script for Rubric API

echo "Starting Rubric API..."
echo "====================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

# Check if dependencies are installed
if ! python3 -c "import fastapi" &> /dev/null; then
    echo "Installing dependencies..."
    pip install -r api/requirements.txt
fi

# Create data directories
mkdir -p api/data/uploads
mkdir -p api/data/outputs

# Start the server
echo ""
echo "Starting server on http://0.0.0.0:8000"
echo "API documentation: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python3 -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

